"""
ResearchMind – LangGraph pipeline.

Graph topology
--------------
START → planner → researcher → critic ──(pass)──→ formatter → END
                                    └──(revise)──→ researcher (retry)

The conditional edge after critic checks needs_revision.
A hard revision cap in the critic node prevents infinite loops.
"""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import StateGraph, START, END

from core.state import ResearchState
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.critic import critic_node
from agents.formatter import formatter_node

logger = logging.getLogger(__name__)


def _route_after_critic(state: ResearchState) -> Literal["researcher", "formatter"]:
    """Conditional edge: re-research if critic flagged revision, else format."""
    if state.get("needs_revision", False):
        logger.info("[Graph] critic requested revision – looping back to researcher")
        return "researcher"
    return "formatter"


def build_graph() -> StateGraph:
    """Construct and compile the research pipeline graph."""
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "critic")

    graph.add_conditional_edges(
        "critic",
        _route_after_critic,
        {"researcher": "researcher", "formatter": "formatter"},
    )

    graph.add_edge("formatter", END)

    return graph.compile()


# Module-level compiled graph – imported by Flask app
research_pipeline = build_graph()


def run_pipeline(query: str, model_name: str) -> ResearchState:
    """
    Entry point for Flask routes.

    Parameters
    ----------
    query      : user's raw research question
    model_name : one of the ModelID literals from llm_factory

    Returns
    -------
    Final ResearchState after all nodes have executed.
    """
    initial_state: ResearchState = {
        "query": query,
        "model_name": model_name,
        "sub_queries": [],
        "raw_findings": [],
        "critique": None,
        "needs_revision": False,
        "revision_count": 0,
        "final_report": None,
        "steps": [],
        "error": None,
    }

    logger.info("[Pipeline] starting query=%r model=%s", query, model_name)
    final_state = research_pipeline.invoke(initial_state)
    logger.info("[Pipeline] complete steps=%d", len(final_state.get("steps", [])))
    return final_state

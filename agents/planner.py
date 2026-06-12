"""
Planner Agent.

Receives the raw user query and breaks it into focused sub-questions
that the Researcher Agent will answer independently.  Returns a
partial ResearchState update.
"""

from __future__ import annotations

import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from core.llm_factory import get_llm
from core.state import ResearchState, AgentStep

logger = logging.getLogger(__name__)


class PlannerOutput(BaseModel):
    sub_queries: List[str] = Field(
        description="List of 3–5 focused sub-questions derived from the main query"
    )
    reasoning: str = Field(description="One sentence explaining the decomposition strategy")


_SYSTEM = """You are a research planning assistant.
Your job is to decompose a broad research question into 3–5 precise,
non-overlapping sub-questions that together fully answer the original query.

Return valid JSON matching this schema exactly:
{{
  "sub_queries": ["...", "...", "..."],
  "reasoning": "..."
}}

Do not include markdown fences or extra keys."""

_HUMAN = "Main research query: {query}"

_prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
_parser = JsonOutputParser(pydantic_object=PlannerOutput)


def planner_node(state: ResearchState) -> dict:
    """LangGraph node: plan sub-queries from the user's question."""
    logger.info("[Planner] decomposing query: %s", state["query"])

    llm = get_llm(state["model_name"])
    chain = _prompt | llm | _parser

    try:
        result: dict = chain.invoke({"query": state["query"]})
        sub_queries: List[str] = result.get("sub_queries", [])
        reasoning: str = result.get("reasoning", "")

        if not sub_queries:
            raise ValueError("Planner returned empty sub_queries list.")

        logger.info("[Planner] produced %d sub-queries", len(sub_queries))
        return {
            "sub_queries": sub_queries,
            "steps": [
                AgentStep(
                    agent="planner",
                    status="done",
                    output=f"Decomposed into {len(sub_queries)} sub-questions. {reasoning}",
                )
            ],
        }

    except Exception as exc:
        logger.exception("[Planner] failed")
        return {
            "sub_queries": [state["query"]],   # fallback: treat original as single query
            "error": str(exc),
            "steps": [
                AgentStep(agent="planner", status="error", output=f"Planner error: {exc}")
            ],
        }

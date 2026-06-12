"""
Critic Agent.

Reads the raw_findings and decides whether they are sufficient to
answer the original query, or whether the pipeline should revise.

Returns:
  critique     – a short paragraph explaining the verdict
  needs_revision – bool controlling the conditional edge in the graph
"""

from __future__ import annotations

import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from core.llm_factory import get_llm
from core.state import ResearchState, AgentStep

logger = logging.getLogger(__name__)

MAX_REVISIONS = 1   # cap re-runs to avoid infinite loops


class CriticOutput(BaseModel):
    verdict: str = Field(description="'pass' or 'revise'")
    critique: str = Field(description="2-3 sentence explanation of the verdict")
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="Specific aspects not covered (empty if verdict is pass)",
    )


_SYSTEM = """You are a strict research quality reviewer.
Given an original query and a set of findings, evaluate whether the findings
comprehensively and accurately address the query.

Return valid JSON:
{{
  "verdict": "pass" | "revise",
  "critique": "...",
  "missing_aspects": ["..."]
}}

Criteria for 'revise':
- Key aspects of the query are unanswered
- Findings are vague or contradictory
- Fewer than 2 sub-questions have substantive answers

Criteria for 'pass':
- The core question is answered with specific facts
- At least 2/3 of sub-questions have solid answers

Do not include markdown fences."""

_HUMAN = """Original query: {query}

Findings:
{findings}

Verdict:"""

_prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
_parser = JsonOutputParser(pydantic_object=CriticOutput)


def critic_node(state: ResearchState) -> dict:
    """LangGraph node: evaluate findings quality."""
    revision_count: int = state.get("revision_count", 0)

    # Hard-stop: don't revise more than MAX_REVISIONS times
    if revision_count >= MAX_REVISIONS:
        logger.info("[Critic] max revisions reached, forcing pass")
        return {
            "critique": "Max revision limit reached. Proceeding with available findings.",
            "needs_revision": False,
            "steps": [
                AgentStep(
                    agent="critic",
                    status="done",
                    output="Max revisions reached – proceeding to formatting.",
                )
            ],
        }

    findings_text = "\n\n".join(state.get("raw_findings", []))
    llm = get_llm(state["model_name"])
    chain = _prompt | llm | _parser

    try:
        result: dict = chain.invoke({"query": state["query"], "findings": findings_text})
        verdict = result.get("verdict", "pass").lower()
        critique = result.get("critique", "")
        missing = result.get("missing_aspects", [])

        needs_revision = verdict == "revise"
        if missing:
            critique += " Missing: " + "; ".join(missing) + "."

        logger.info("[Critic] verdict=%s revision_count=%d", verdict, revision_count)

        return {
            "critique": critique,
            "needs_revision": needs_revision,
            "revision_count": revision_count + (1 if needs_revision else 0),
            "steps": [
                AgentStep(
                    agent="critic",
                    status="done",
                    output=f"Verdict: {verdict.upper()}. {critique}",
                )
            ],
        }

    except Exception as exc:
        logger.exception("[Critic] evaluation failed")
        return {
            "critique": f"Critic failed: {exc}. Proceeding anyway.",
            "needs_revision": False,
            "steps": [
                AgentStep(agent="critic", status="error", output=f"Critic error: {exc}")
            ],
        }

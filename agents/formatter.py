"""
Formatter Agent.

Synthesises raw_findings into a clean, structured JSON report.
This is the terminal node in the graph.

The JSON schema is intentional: structured output can be consumed
downstream (export, database storage, API response) without extra
parsing by the caller.
"""

from __future__ import annotations

import json
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from core.llm_factory import get_llm
from core.state import ResearchState, AgentStep

logger = logging.getLogger(__name__)


class ReportSection(BaseModel):
    heading: str = Field(description="Section heading")
    content: str = Field(description="2–4 sentence paragraph for this section")


class FinalReport(BaseModel):
    title: str = Field(description="Descriptive report title")
    executive_summary: str = Field(description="3–4 sentence overview of key findings")
    sections: List[ReportSection] = Field(description="Main body sections (3–5)")
    key_takeaways: List[str] = Field(description="3–5 bullet-point takeaways")
    limitations: str = Field(description="Brief note on what the research did not cover")
    model_used: str = Field(description="Model that generated this report")


_SYSTEM = """You are a professional research report writer.
Synthesise the provided findings into a well-structured JSON report.

Return ONLY valid JSON matching this schema – no markdown fences, no preamble:
{{
  "title": "...",
  "executive_summary": "...",
  "sections": [
    {{"heading": "...", "content": "..."}},
    ...
  ],
  "key_takeaways": ["...", "..."],
  "limitations": "...",
  "model_used": "{model_name}"
}}

Be factual. Prefer specific details over vague generalisations.
Do not repeat the same point across sections."""

_HUMAN = """Original query: {query}

Research findings:
{findings}

Critic's notes (if any): {critique}

Report:"""

_prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
_parser = JsonOutputParser(pydantic_object=FinalReport)


def formatter_node(state: ResearchState) -> dict:
    """LangGraph node: format findings into a structured JSON report."""
    findings_text = "\n\n".join(state.get("raw_findings", []))
    critique = state.get("critique", "None")
    model_name = state["model_name"]

    llm = get_llm(model_name)
    chain = _prompt | llm | _parser

    try:
        result: dict = chain.invoke(
            {
                "query": state["query"],
                "findings": findings_text,
                "critique": critique,
                "model_name": model_name,
            }
        )

        # Ensure model_used is set even if the LLM omits it
        result.setdefault("model_used", model_name)

        report_json = json.dumps(result, indent=2)
        logger.info("[Formatter] report generated (%d chars)", len(report_json))

        return {
            "final_report": report_json,
            "steps": [
                AgentStep(
                    agent="formatter",
                    status="done",
                    output=f"Report compiled: {result.get('title', 'Untitled')}",
                )
            ],
        }

    except Exception as exc:
        logger.exception("[Formatter] failed to format report")
        fallback = json.dumps(
            {
                "title": "Research Report",
                "executive_summary": "Formatting failed – raw findings below.",
                "sections": [{"heading": "Raw Findings", "content": findings_text[:1000]}],
                "key_takeaways": [],
                "limitations": "Formatter error: " + str(exc),
                "model_used": model_name,
            },
            indent=2,
        )
        return {
            "final_report": fallback,
            "steps": [
                AgentStep(agent="formatter", status="error", output=f"Formatter error: {exc}")
            ],
        }

"""
Researcher Agent.

For each sub-query produced by the Planner, this agent uses a
Wikipedia search tool (via LangChain) to retrieve grounded information
and synthesise a concise finding.

Design notes
------------
- We iterate sub_queries sequentially to keep token usage predictable.
- Each finding is appended to raw_findings (annotated list field in state).
- If a single sub-query fails we log the error and continue; partial
  results are better than a full abort.
"""

from __future__ import annotations

import logging
from typing import List

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.prompts import ChatPromptTemplate

from core.llm_factory import get_llm
from core.state import ResearchState, AgentStep

logger = logging.getLogger(__name__)

# Wikipedia tool – no API key needed, rate-limited by the wrapper
_wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
)

_SYSTEM = """You are a research assistant with access to encyclopedia knowledge.
Given a focused question and relevant context retrieved from Wikipedia,
write a clear, factual, 2-4 sentence answer.
Cite the key fact or figure where possible.
Do not pad with filler. If the context is insufficient, say so briefly."""

_HUMAN = """Sub-question: {sub_query}

Retrieved context:
{context}

Answer:"""

_prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])

# Extracts a short Wikipedia-friendly search term from a long sub-query
_KW_SYSTEM = """Extract a short Wikipedia search keyword phrase (3-6 words max) from the question.
Return only the keyword phrase, nothing else. No punctuation, no explanation."""
_KW_HUMAN = "Question: {sub_query}"
_kw_prompt = ChatPromptTemplate.from_messages([("system", _KW_SYSTEM), ("human", _KW_HUMAN)])


def _extract_search_term(sub_query: str, model_name: str) -> str:
    """Distil a long sub-query into a short Wikipedia-friendly keyword phrase."""
    try:
        llm = get_llm(model_name)
        chain = _kw_prompt | llm
        result = chain.invoke({"sub_query": sub_query})
        keyword = result.content.strip().strip('"').strip("'")
        logger.info("[Researcher] keyword extracted: %r → %r", sub_query[:60], keyword)
        return keyword
    except Exception as exc:
        logger.warning("[Researcher] keyword extraction failed: %s", exc)
        # Fallback: take first 60 chars of sub-query
        return sub_query[:60]


def _research_single(sub_query: str, model_name: str) -> str:
    """Fetch Wikipedia context and synthesise an answer for one sub-query."""
    search_term = _extract_search_term(sub_query, model_name)
    try:
        context = _wiki_tool.run(search_term)
        if not context or not context.strip():
            raise ValueError("Empty response from Wikipedia.")
    except Exception as exc:
        logger.warning("[Researcher] Wikipedia lookup failed for %r: %s", search_term, exc)
        context = "No Wikipedia context available. Answer from general knowledge."

    llm = get_llm(model_name)
    chain = _prompt | llm
    response = chain.invoke({"sub_query": sub_query, "context": context})
    return response.content.strip()


def researcher_node(state: ResearchState) -> dict:
    """LangGraph node: answer each sub-query and accumulate findings."""
    sub_queries: List[str] = state.get("sub_queries", [])
    model_name: str = state["model_name"]

    logger.info("[Researcher] handling %d sub-queries", len(sub_queries))

    findings: List[str] = []
    errors: List[str] = []

    for i, sq in enumerate(sub_queries, 1):
        logger.info("[Researcher] sub-query %d/%d: %s", i, len(sub_queries), sq)
        try:
            finding = _research_single(sq, model_name)
            findings.append(f"**Q{i}: {sq}**\n{finding}")
        except Exception as exc:
            logger.exception("[Researcher] failed on sub-query %r", sq)
            errors.append(str(exc))
            findings.append(f"**Q{i}: {sq}**\nCould not retrieve answer: {exc}")

    summary = f"Answered {len(sub_queries) - len(errors)}/{len(sub_queries)} sub-questions."
    if errors:
        summary += f" {len(errors)} sub-question(s) failed."

    return {
        "raw_findings": findings,
        "steps": [
            AgentStep(agent="researcher", status="done" if not errors else "error", output=summary)
        ],
    }

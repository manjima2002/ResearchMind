"""
ResearchMind – shared graph state.

Every agent reads from and writes to a ResearchState instance.
LangGraph passes this dict through the node chain; we never mutate
fields in-place – always return a partial dict with only the keys
that changed so the graph can merge correctly.
"""

from __future__ import annotations

from typing import Annotated, List, Optional
from typing_extensions import TypedDict
import operator


class AgentStep(TypedDict):
    agent: str          # "planner" | "researcher" | "critic" | "formatter"
    status: str         # "running" | "done" | "error"
    output: str         # human-readable summary of what this step produced


# operator.add is used by LangGraph to merge list fields across parallel branches
class ResearchState(TypedDict):
    query: str
    model_name: str

    sub_queries: List[str]
    raw_findings: Annotated[List[str], operator.add]   # researcher appends here
    critique: Optional[str]                             # critic's verdict
    needs_revision: bool
    revision_count: int

    final_report: Optional[str]                         # JSON string from formatter
    steps: Annotated[List[AgentStep], operator.add]     # live trace shown in UI

    error: Optional[str]

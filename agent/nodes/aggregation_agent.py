"""
Aggregation Agent — LangGraph subgraph.

Hierarchical map-reduce: segments → sections → chapters.
Runs aggregate_sections then aggregate_chapters sequentially inside a
subgraph so the parent ingestion pipeline sees a single "aggregation_agent"
node.

State mapping (subgraph <-> parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id        — document identifier passed in from parent
  Subgraph outputs (auto-mapped back to parent):
    section_ids   — list of persisted section summary ObjectIds
    chapter_ids   — list of persisted chapter summary ObjectIds
  Shared (reducer):
    errors        — accumulated error messages

Topology:
  START -> aggregate_sections -> aggregate_chapters -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.nodes.aggregation import (
    aggregate_chapters_node,
    aggregate_sections_node,
)
from agent.state import AggregationAgentState


def build_aggregation_agent_graph():
    """
    Compile the aggregation agent subgraph.

    Returns a compiled StateGraph[AggregationAgentState] ready to be added as a
    node in the parent ingestion graph:

        parent.add_node("aggregation_agent", build_aggregation_agent_graph())
    """
    builder = StateGraph(AggregationAgentState)

    builder.add_node("aggregate_sections", aggregate_sections_node)
    builder.add_node("aggregate_chapters", aggregate_chapters_node)

    builder.add_edge(START, "aggregate_sections")
    builder.add_edge("aggregate_sections", "aggregate_chapters")
    builder.add_edge("aggregate_chapters", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

aggregation_agent_graph = build_aggregation_agent_graph()

"""
LangGraph graph definitions.

Compiled graphs:
  - build_ingestion_graph(): PDF → MongoDB artifacts pipeline
  - build_query_graph(): user query → Answer pipeline
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.nodes.ingestion_agent import build_ingestion_agent_graph
from agent.nodes.aggregation_agent import build_aggregation_agent_graph
from agent.nodes.analysis_agent import build_analysis_agent_graph
from agent.nodes.embedding import embed_segments_node
from agent.nodes.query_agents import (
    query_agent_node,
    route_after_query_agent,
)
from agent.nodes.global_reasoning_agent import build_global_reasoning_graph
from agent.nodes.retrieval_agent import build_retrieval_graph
from agent.nodes.segmentation_agent import build_segmentation_agent_graph
from agent.state import IngestionState, QueryState


# ---------------------------------------------------------------------------
# Ingestion Graph
# ---------------------------------------------------------------------------


def build_ingestion_graph():
    """
    Build and compile the ingestion pipeline graph.

    Topology:
      START → ingestion_agent (subgraph: marker_ocr → preprocess_images → enrich_pages)
            → segmentation_agent (subgraph: toc_agent ↔ tool_executor → build_segments)
            → analysis_agent (subgraph: run_analysis_batched)
            → embed_segments
            → aggregation_agent (subgraph: aggregate_sections → aggregate_chapters)
            → END
    """
    builder = StateGraph(IngestionState)

    builder.add_node("ingestion_agent", build_ingestion_agent_graph())
    builder.add_node("segmentation_agent", build_segmentation_agent_graph())
    builder.add_node("analysis_agent", build_analysis_agent_graph())
    builder.add_node("embed_segments", embed_segments_node)
    builder.add_node("aggregation_agent", build_aggregation_agent_graph())

    builder.add_edge(START, "ingestion_agent")
    builder.add_edge("ingestion_agent", "segmentation_agent")

    # segmentation_agent fan-out: analysis_agent and embed_segments run in parallel
    builder.add_edge("segmentation_agent", "analysis_agent")
    builder.add_edge("segmentation_agent", "embed_segments")

    # Both branches converge at aggregation_agent (LangGraph waits for all incoming edges)
    builder.add_edge("analysis_agent", "aggregation_agent")
    builder.add_edge("embed_segments", "aggregation_agent")

    builder.add_edge("aggregation_agent", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Query Graph
# ---------------------------------------------------------------------------


def build_query_graph():
    """
    Build and compile the query pipeline graph.

    Topology:
      START → query_agent → [handoff_to_global_reasoning] → global_reasoning → query_agent
                          → [handoff_to_retrieval]         → retrieval        → query_agent
                          → [no tool calls]                → END

    query_agent is a pure router. It binds two handoff tools and calls whichever
    matches the query type:
      - global_reasoning: structured summary analysis (MongoDB, multi-hop reasoning)
      - retrieval:        raw text search (Qdrant hybrid RAG, dense + sparse)

    Both subgraphs share doc_id / query / answer with QueryState via LangGraph's
    field-name auto-mapping. Each subgraph's private message channel is fully
    visible as individual steps in LangGraph Studio.
    """
    builder = StateGraph(QueryState)

    builder.add_node("query_agent", query_agent_node)
    builder.add_node("global_reasoning", build_global_reasoning_graph())
    builder.add_node("retrieval", build_retrieval_graph())

    builder.add_edge(START, "query_agent")
    builder.add_conditional_edges(
        "query_agent",
        route_after_query_agent,
        {
            "global_reasoning": "global_reasoning",
            "retrieval": "retrieval",
            END: END,
        },
    )
    builder.add_edge("global_reasoning", "query_agent")
    builder.add_edge("retrieval", "query_agent")

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instances
# Required by LangGraph Studio (referenced in langgraph.json)
# ---------------------------------------------------------------------------

ingestion_graph = build_ingestion_graph()
query_graph = build_query_graph()


# Convenience accessors (used by main.py CLI)
def get_ingestion_graph():
    return ingestion_graph


def get_query_graph():
    return query_graph

"""
LangGraph state definitions.

Key principle: state holds ONLY ids, counts, flags, and final small outputs.
All heavy text artifacts (page text, segment text, full analyses)
are written to disk / MongoDB by the producing node and read back by id in
consuming nodes.

Message fields:
  - segmentation_messages     : TOC scanner ReAct loop (fetch_pages_window tool)
  - query_agent_messages      : Query agent ReAct loop (router)
  - global_reasoning_messages : Global Reasoning subgraph ReAct loop
                                (auto-mapped back from subgraph — visible in Studio)
  - retrieval_messages        : Retrieval subgraph ReAct loop
                                (auto-mapped back from subgraph — visible in Studio)

Subgraphs:
  - AggregationAgentState   : aggregation_agent subgraph
                                (aggregate_sections → aggregate_chapters)
  - LocalAnalysisAgentState   : analysis_agent subgraph
                                (run_analysis_batched)
  - SegmentationAgentState    : segmentation_agent subgraph
                                (toc_agent ↔ tool_executor → build_segments)
  - IngestionAgentState       : ingestion_agent subgraph
                                (marker_ocr → preprocess_images → enrich_pages)
"""

from __future__ import annotations

import operator
from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agent.schemas import Answer


class AggregationAgentState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str

    # ── Subgraph outputs (auto-mapped back to parent) ────────────────────────
    section_ids: list[str]
    chapter_ids: list[str]

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class LocalAnalysisAgentState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str
    run_id: str
    segment_ids: list[str]

    # ── Subgraph outputs (auto-mapped back to parent) ────────────────────────
    # operator.add merges per-segment lists into one running list
    analyzed_segment_ids: Annotated[list[str], operator.add]

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class SegmentationAgentState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str
    run_id: str
    segment_ids: list[str]
    toc_found: bool

    # ── Subgraph-private message channel ──────────────────────────────────────
    # Accumulates AIMessage / ToolMessage pairs for the agent's ReAct loop.
    # Not visible in the parent IngestionState — scoped entirely to the subgraph,
    # except that IngestionState also declares segmentation_messages for Studio
    # visibility (LangGraph auto-maps via field-name matching).
    segmentation_messages: Annotated[list[AnyMessage], add_messages]

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class IngestionAgentState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str
    name: str  # filename as it appears in Input/ (e.g. "ICICI Bank Report.pdf")
    run_id: str

    # ── Subgraph-private counters ─────────────────────────────────────────────
    page_count: int
    image_count: int
    content_image_count: int
    icon_image_count: int
    enriched_pages: int
    images_described: int
    icons_removed: int
    missing_images: int

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class IngestionState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────────
    doc_id: str
    name: str  # filename as it appears in Input/ (e.g. "ICICI Bank Report.pdf")
    run_id: str

    # ── ingestion_agent subgraph outputs (auto-mapped back) ──────────────────
    page_count: int
    image_count: int
    content_image_count: int
    icon_image_count: int
    enriched_pages: int
    images_described: int
    icons_removed: int
    missing_images: int

    # ── Segmentation subgraph outputs (auto-mapped back) ──────────────────
    segment_ids: list[str]
    toc_found: bool

    # Tool-call / LLM message history for the segmentation ReAct loop.
    # add_messages reducer ensures messages are appended, not replaced.
    segmentation_messages: Annotated[list[AnyMessage], add_messages]

    # ── Analysis subgraph outputs (auto-mapped back) ────────────────────────
    # operator.add merges per-segment lists into one running list
    analyzed_segment_ids: Annotated[list[str], operator.add]

    # ── Embedding node ────────────────────────────────────────────────────────
    embedded_segment_count: int

    # ── Aggregation subgraph outputs (auto-mapped back) ────────────────────────
    section_ids: list[str]
    chapter_ids: list[str]

    # ── Shared ────────────────────────────────────────────────────────────────
    # Append-only error log written to the runs collection in Mongo
    errors: Annotated[list[str], operator.add]


class GlobalReasoningState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str
    query: str
    answer: Answer | None

    # ── Scope hints (auto-mapped from QueryState via matching field names) ─────
    # Set by query_agent from handoff tool args; None means "consider everything".
    reasoning_query: str | None  # refined question for the subgraph
    section_names: list[str] | None  # sections to restrict analysis to
    chapter_names: list[str] | None  # chapters to restrict analysis to

    # ── Subgraph-private message channel ──────────────────────────────────────
    # Accumulates AIMessage / ToolMessage pairs for the agent's ReAct loop.
    # Not visible in the parent QueryState — scoped entirely to the subgraph.
    global_reasoning_messages: Annotated[list[AnyMessage], add_messages]

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class RetrievalState(TypedDict):
    # ── Shared with parent graph (auto-mapped by LangGraph subgraph machinery) ─
    doc_id: str
    query: str
    answer: Answer | None

    # ── Scope hints (auto-mapped from QueryState via matching field names) ─────
    retrieval_query: str | None  # refined search query for the subgraph
    retrieval_section_names: list[str] | None
    retrieval_chapter_names: list[str] | None

    # ── Subgraph-private message channel ──────────────────────────────────────
    retrieval_messages: Annotated[list[AnyMessage], add_messages]

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]


class QueryState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────────
    doc_id: str
    query: str
    run_id: str

    # ── Query Agent ReAct loop ────────────────────────────────────────────────
    # Accumulates AIMessage / ToolMessage pairs for the agent's ReAct loop.
    # add_messages reducer appends instead of replacing.
    query_agent_messages: Annotated[list[AnyMessage], add_messages]

    # ── Subgraph message channels (auto-mapped via field-name matching) ────────
    # These are written by the subgraphs and mapped back to the parent state
    # automatically by LangGraph, making the full ReAct traces visible in Studio.
    global_reasoning_messages: Annotated[list[AnyMessage], add_messages]
    retrieval_messages: Annotated[list[AnyMessage], add_messages]

    # ── Handoff scope — Global Reasoning ─────────────────────────────────────
    # Auto-mapped to GlobalReasoningState by LangGraph field-name matching.
    reasoning_query: str | None  # refined question for the subgraph
    section_names: list[str] | None  # sections to restrict analysis to
    chapter_names: list[str] | None  # chapters to restrict analysis to

    # ── Handoff scope — Retrieval ─────────────────────────────────────────────
    # Auto-mapped to RetrievalState by LangGraph field-name matching.
    retrieval_query: str | None
    retrieval_section_names: list[str] | None
    retrieval_chapter_names: list[str] | None

    # ── Output ────────────────────────────────────────────────────────────────
    answer: Answer | None

    # ── Shared ────────────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]

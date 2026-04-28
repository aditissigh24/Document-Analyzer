"""
Segmentation Agent — LangGraph subgraph.

ReAct-style TOC-extraction loop that scans enriched_pages/ windows for a
document's Table of Contents, then builds and persists segment artifacts.

State mapping (subgraph <-> parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id            — document identifier passed in from parent
    run_id            — run identifier passed in from parent
    segment_ids       — list of persisted segment ObjectIds written back to parent
    toc_found         — whether a real TOC was found
  Private keys (scoped to this subgraph only):
    segmentation_messages — ReAct message channel

  IngestionState also declares segmentation_messages so the subgraph's message
  channel is auto-mapped back and visible in LangGraph Studio.

Topology:
  START -> toc_agent -> [has tool_calls?]
    -> tool_executor -> toc_agent  (loop)
    -> build_segments -> END

Tools:
  fetch_pages_window — reads enriched_pages/ windows
  submit_toc_result  — typed "done" signal whose args are read by build_segments
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool as lc_tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.nodes.segmentation import (
    _build_segments_from_toc,
    _build_whole_doc_segments,
    _to_mongo_shape,
    _write_segments_json,
)
from agent.prompts import TOC_EXTRACTION_SYSTEM
from agent.schemas import TOCEntry, TOCExtraction
from agent.state import SegmentationAgentState
from agent.tools.file_tools import fetch_pages_window
from config import settings
import db.repositories as repo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# "Done" signal tool
# ---------------------------------------------------------------------------


@lc_tool
def submit_toc_result(
    found: bool,
    entries: list[dict],
    reasoning: str = "",
) -> str:
    """
    Call this tool ONCE when you have finished scanning and are ready to submit
    your final Table of Contents finding. Do NOT call fetch_pages_window after
    calling this tool.

    Args:
        found:    True if a real TOC with section names and page numbers was found.
        entries:  List of TOC entries. Each entry must have:
                    chapter_name (str, may be empty),
                    section_name (str),
                    start_page   (int, logical/printed page number),
                    end_page     (int, logical/printed page number).
        reasoning: Brief explanation of what you found.
    """
    return f"TOC submission recorded: found={found}, entries={len(entries)}"


_ALL_TOOLS = [fetch_pages_window, submit_toc_result]

segmentation_tool_node = ToolNode(_ALL_TOOLS, messages_key="segmentation_messages")

_SYSTEM_PROMPT = (
    TOC_EXTRACTION_SYSTEM
    + """

SCANNING INSTRUCTIONS:
1. Call fetch_pages_window(1, 5) to scan physical pages 1 to 5.
2. If a Table of Contents is found -> immediately call submit_toc_result with found=True
   and ALL entries from the TOC. Use the LOGICAL (printed) page numbers.
3. If no TOC -> call fetch_pages_window(6, 10), then 11-15, 16-20, 21-25, 26-30.
4. After the last window (or whenever you confirm no TOC exists) -> call
   submit_toc_result with found=False.

You MUST call submit_toc_result exactly once to finish. Never call
fetch_pages_window after submit_toc_result.

Example entry for "Bank at a Glance | 02":
  chapter_name="INTEGRATED REPORT", section_name="Bank at a Glance",
  start_page=2, end_page=3
"""
)

_INITIAL_USER_MSG = (
    "Please scan this document for a Table of Contents. "
    "Start with fetch_pages_window(1, 5). "
    "When done, call submit_toc_result with your findings."
)


def _trim_messages_for_context(messages: list) -> list:
    """
    Keep: SystemMessage + first HumanMessage + the most recent (AIMessage+tool_call,
    ToolMessage) pair so the LLM sees the last window result but not older ones.
    This prevents context blowup across multiple windows.
    """
    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    human_msgs = [m for m in messages if isinstance(m, HumanMessage)]

    recent_pair: list = []
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and not recent_pair:
            recent_pair.insert(0, msg)
        elif isinstance(msg, AIMessage) and recent_pair:
            recent_pair.insert(0, msg)
            break

    return system_msgs[:1] + human_msgs[:1] + recent_pair


# ---------------------------------------------------------------------------
# Node 1 — TOC agent (LLM with tools bound)
# ---------------------------------------------------------------------------


async def toc_agent_node(state: SegmentationAgentState) -> dict:
    """
    LLM node that scans for the TOC by calling fetch_pages_window.

    First call: creates [SystemMessage, HumanMessage] and persists them to state
    along with the AIMessage response so subsequent calls can find them.

    Subsequent calls: trims to [system, user, last-AI-tool-call, last-ToolMessage]
    so only the most recent window content is in context.

    Terminates when the LLM produces an AIMessage with no tool_calls (conclusion).
    """
    seg_msgs = list(state.get("segmentation_messages", []))

    if not any(isinstance(m, SystemMessage) for m in seg_msgs):
        initial = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=_INITIAL_USER_MSG),
        ]
        msgs_to_send = initial
    else:
        msgs_to_send = _trim_messages_for_context(seg_msgs)
        initial = []

    llm = get_llm("heavy")
    llm_with_tools = llm.bind_tools(_ALL_TOOLS)

    sem = get_semaphore()
    async with sem:
        response: AIMessage = await llm_invoke(llm_with_tools, msgs_to_send)

    logger.info(
        "toc_agent: tool_calls=%d, content_len=%d",
        len(getattr(response, "tool_calls", []) or []),
        len(str(response.content)),
    )
    return {"segmentation_messages": initial + [response]}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def route_after_toc_agent(state: SegmentationAgentState) -> str:
    """
    Route to tool_executor if the last AI message has any tool_calls.
    Once the LLM calls submit_toc_result, the ToolNode runs it, adds a ToolMessage,
    then on the next toc_agent call the LLM will have no more tool_calls to make
    and we route to build_segments.

    Special case: if the last AI message called submit_toc_result we skip back
    to tool_executor so that call gets executed, but after that there are no
    more tool_calls so the next toc_agent invocation ends the loop.
    """
    seg_msgs = state.get("segmentation_messages", [])
    if not seg_msgs:
        return "build_segments"
    last = seg_msgs[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tool_executor"
    return "build_segments"


def _extract_toc_from_submit_call(seg_msgs: list) -> TOCExtraction | None:
    """
    Walk the message history and find the arguments passed to submit_toc_result.
    Returns a TOCExtraction built directly from those args, or None if not found.
    """
    for msg in reversed(seg_msgs):
        if not isinstance(msg, AIMessage):
            continue
        for tc in getattr(msg, "tool_calls", []) or []:
            if tc.get("name") == "submit_toc_result":
                args = tc.get("args", {})
                raw_entries = args.get("entries", [])
                entries = []
                for e in raw_entries:
                    try:
                        entries.append(
                            TOCEntry(
                                chapter_name=e.get("chapter_name", ""),
                                section_name=e.get("section_name", ""),
                                start_page=int(e.get("start_page", 0)),
                                end_page=int(e.get("end_page", 0)),
                            )
                        )
                    except Exception:
                        pass
                return TOCExtraction(
                    found=bool(args.get("found", False)),
                    entries=entries,
                    reasoning=args.get("reasoning", ""),
                )
    return None


# ---------------------------------------------------------------------------
# Node 2 — Build segments (after TOC agent finishes scanning)
# ---------------------------------------------------------------------------


async def build_segments_node(state: SegmentationAgentState) -> dict:
    """
    Read the TOC directly from the submit_toc_result tool call args —
    no secondary LLM parse needed. Then build and persist segments.
    """
    doc_id = state["doc_id"]
    seg_msgs = state.get("segmentation_messages", [])

    toc = _extract_toc_from_submit_call(seg_msgs)

    if toc is None:
        logger.warning(
            "submit_toc_result not found in message history — whole-doc fallback"
        )
        toc = TOCExtraction(
            found=False, entries=[], reasoning="No submit_toc_result call found"
        )

    logger.info(
        "TOC result: found=%s, entries=%d, reasoning=%r",
        toc.found,
        len(toc.entries),
        toc.reasoning[:80],
    )

    toc_entries = [e.model_dump() for e in toc.entries]
    await asyncio.to_thread(repo.upsert_toc, doc_id, toc.found, toc_entries)
    logger.info(
        "TOC persisted to MongoDB for doc %s (found=%s, %d entries)",
        doc_id,
        toc.found,
        len(toc_entries),
    )

    if toc.found and toc.entries:
        segments = await asyncio.to_thread(
            _build_segments_from_toc, doc_id, toc.entries
        )
    else:
        segments = await asyncio.to_thread(_build_whole_doc_segments, doc_id)

    if not segments:
        segments = await asyncio.to_thread(_build_whole_doc_segments, doc_id)

    segment_ids: list[str] = []
    for seg in segments:
        mongo_doc = _to_mongo_shape(seg, doc_id)
        sid = await asyncio.to_thread(repo.insert_segment, doc_id, mongo_doc)
        segment_ids.append(sid)

    if settings.write_segments_json:
        await asyncio.to_thread(_write_segments_json, doc_id, segments)

    logger.info(
        "build_segments: doc=%s toc_found=%s segments=%d json_written=%s",
        doc_id,
        toc.found,
        len(segment_ids),
        settings.write_segments_json,
    )

    return {
        "segment_ids": segment_ids,
        "toc_found": toc.found,
    }


# ---------------------------------------------------------------------------
# Subgraph builder
# ---------------------------------------------------------------------------


def build_segmentation_agent_graph():
    """
    Compile the segmentation agent subgraph.

    Returns a compiled StateGraph[SegmentationAgentState] ready to be added as a
    node in the parent ingestion graph:

        parent.add_node("segmentation_agent", build_segmentation_agent_graph())
    """
    builder = StateGraph(SegmentationAgentState)

    builder.add_node("toc_agent", toc_agent_node)
    builder.add_node("tool_executor", segmentation_tool_node)
    builder.add_node("build_segments", build_segments_node)

    builder.add_edge(START, "toc_agent")
    builder.add_conditional_edges(
        "toc_agent",
        route_after_toc_agent,
        {"tool_executor": "tool_executor", "build_segments": "build_segments"},
    )
    builder.add_edge("tool_executor", "toc_agent")
    builder.add_edge("build_segments", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

segmentation_agent_graph = build_segmentation_agent_graph()

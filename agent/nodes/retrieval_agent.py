"""
Retrieval Agent — LangGraph subgraph.

This subgraph runs a ReAct loop that answers questions by searching the document's
vector index with hybrid RAG (dense Titan + sparse BM42, RRF fusion). It is compiled
as an independent StateGraph and added as a single node in the parent query graph.

State mapping (subgraph ↔ parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id                    — document identifier passed in from parent
    query                     — original user question passed in from parent
    answer                    — final Answer object written back to parent
    retrieval_query           — refined search query from handoff args
    retrieval_section_names   — section scope hints from handoff args
    retrieval_chapter_names   — chapter scope hints from handoff args
  Private keys (scoped to this subgraph only):
    retrieval_messages        — ReAct message channel

Topology:
  START → retrieval_agent → [has tool_calls?]
    → retrieval_tools → retrieval_agent  (loop)
    → END              (no tool calls — answer set)

Tools are defined in agent/tools/retrieval/ (hybrid_search.py).
"""

from __future__ import annotations

import logging

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode

from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.message_utils import sanitize_tool_messages
from agent.prompts import RETRIEVAL_AGENT_SYSTEM
from agent.schemas import Answer
from agent.state import RetrievalState
from agent.tools.retrieval import RETRIEVAL_AGENT_TOOLS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ToolNode
# ---------------------------------------------------------------------------

retrieval_tool_node = ToolNode(
    RETRIEVAL_AGENT_TOOLS,
    messages_key="retrieval_messages",
)


# ---------------------------------------------------------------------------
# Message trimming helper
# ---------------------------------------------------------------------------


def _trim_messages_for_context(messages: list) -> list:
    """
    Keep: last SystemMessage + last HumanMessage + the most recent AIMessage
    that has tool_calls, plus every ToolMessage that responds to one of those
    tool_call_ids.

    OpenAI requires that an AIMessage with tool_calls is ALWAYS paired with a
    ToolMessage for EACH tool_call_id; otherwise the API returns a 400. So when
    parallel tool calls happen we must keep all of their ToolMessage responses
    together — never just the last one.
    """
    from langchain_core.messages import ToolMessage

    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    human_msgs = [m for m in messages if isinstance(m, HumanMessage)]

    last_ai_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            last_ai_idx = i
            break

    recent_block: list = []
    if last_ai_idx >= 0:
        ai_msg = messages[last_ai_idx]
        wanted_ids = {tc.get("id") for tc in (ai_msg.tool_calls or [])}
        tool_msgs = [
            m
            for m in messages[last_ai_idx + 1 :]
            if isinstance(m, ToolMessage) and m.tool_call_id in wanted_ids
        ]
        recent_block = [ai_msg] + tool_msgs

    return system_msgs[-1:] + human_msgs[-1:] + recent_block


# ---------------------------------------------------------------------------
# Agent node
# ---------------------------------------------------------------------------


async def retrieval_agent_node(state: RetrievalState) -> dict:
    """
    LangGraph node: ReAct agent for hybrid RAG retrieval.

    On a new run it builds a scoped HumanMessage from retrieval_query,
    retrieval_section_names, and retrieval_chapter_names (all passed in via
    handoff args). Falls back to the raw query if no refined query was given.

    Sets state.answer when the LLM responds with no tool calls.
    """
    msgs = list(state.get("retrieval_messages") or [])

    is_new_run = not any(isinstance(m, HumanMessage) for m in msgs)

    if is_new_run:
        system_prompt = RETRIEVAL_AGENT_SYSTEM.format(doc_id=state["doc_id"])

        retrieval_query = state.get("retrieval_query") or state["query"]
        section_names = state.get("retrieval_section_names")
        chapter_names = state.get("retrieval_chapter_names")

        scope_lines: list[str] = [f"Query: {retrieval_query}"]
        if section_names:
            scope_lines.append(f"Scope — sections: {', '.join(section_names)}")
        if chapter_names:
            scope_lines.append(f"Scope — chapters: {', '.join(chapter_names)}")

        human_content = "\n".join(scope_lines)

        initial: list = [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_content),
        ]
        msgs_to_send = initial[1:]  # skip RemoveMessage — only for the reducer
    else:
        initial = []
        msgs_to_send = sanitize_tool_messages(_trim_messages_for_context(msgs))

    llm = get_llm("heavy")
    llm_with_tools = llm.bind_tools(RETRIEVAL_AGENT_TOOLS)

    sem = get_semaphore()
    async with sem:
        response: AIMessage = await llm_invoke(llm_with_tools, msgs_to_send)

    logger.info(
        "retrieval_agent: tool_calls=%d",
        len(getattr(response, "tool_calls", []) or []),
    )

    updates: dict = {"retrieval_messages": initial + [response]}

    if not getattr(response, "tool_calls", None):
        text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        updates["answer"] = Answer(answer=text, citations=[], confidence=0.85)

    return updates


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------


def route_after_retrieval_agent(state: RetrievalState) -> str:
    """
    Routes to retrieval_tools when the last AIMessage has pending tool calls,
    otherwise to END (agent produced its final text answer).
    """
    msgs = state.get("retrieval_messages") or []
    for msg in reversed(msgs):
        if isinstance(msg, AIMessage):
            return "retrieval_tools" if getattr(msg, "tool_calls", None) else END
    return END


# ---------------------------------------------------------------------------
# Subgraph builder
# ---------------------------------------------------------------------------


def build_retrieval_graph():
    """
    Compile the retrieval subgraph.

    Returns a compiled StateGraph[RetrievalState] ready to be added as a
    node in the parent query graph:

        parent.add_node("retrieval", build_retrieval_graph())
    """
    builder = StateGraph(RetrievalState)

    builder.add_node("retrieval_agent", retrieval_agent_node)
    builder.add_node("retrieval_tools", retrieval_tool_node)

    builder.add_edge(START, "retrieval_agent")
    builder.add_conditional_edges(
        "retrieval_agent",
        route_after_retrieval_agent,
        {"retrieval_tools": "retrieval_tools", END: END},
    )
    builder.add_edge("retrieval_tools", "retrieval_agent")

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

retrieval_graph = build_retrieval_graph()

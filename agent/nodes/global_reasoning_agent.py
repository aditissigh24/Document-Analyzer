"""
Global Reasoning Agent — LangGraph subgraph.

This subgraph runs a ReAct loop that answers open-ended analytical questions
about a processed document. It is compiled as an independent StateGraph and
added as a single node in the parent query graph.

State mapping (subgraph ↔ parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id   — document identifier passed in from parent
    query    — user question passed in from parent
    answer   — final Answer object written back to parent
  Private keys (scoped to this subgraph only):
    global_reasoning_messages — ReAct message channel

Topology:
  START → global_reasoning_agent → [has tool_calls?]
    → global_reasoning_tools → global_reasoning_agent  (loop)
    → END                     (no tool calls — answer set)

Tools are defined in agent/tools/global_reasoning/ (section_tools.py + chapter_tools.py).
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
from agent.prompts import GLOBAL_REASONING_SYSTEM
from agent.schemas import Answer
from agent.state import GlobalReasoningState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

from agent.tools.global_reasoning import GLOBAL_REASONING_AGENT_TOOLS  # noqa: E402

# ---------------------------------------------------------------------------
# ToolNode
# ---------------------------------------------------------------------------

global_reasoning_tool_node = ToolNode(
    GLOBAL_REASONING_AGENT_TOOLS,
    messages_key="global_reasoning_messages",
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


async def global_reasoning_agent_node(state: GlobalReasoningState) -> dict:
    """
    LangGraph node: ReAct agent for open-ended document reasoning.

    Detects new runs by checking whether the current query already has a
    HumanMessage in the channel. On a new run it emits RemoveMessage to clear
    stale checkpoint state, then builds a fresh System + Human pair.
    On subsequent calls (tool results arrived) it trims the channel and
    continues the loop.

    Sets state.answer when the LLM responds with no tool calls.
    """
    msgs = list(state.get("global_reasoning_messages") or [])
    query = state["query"]

    is_new_run = not any(isinstance(m, HumanMessage) for m in msgs)

    if is_new_run:
        system_prompt = GLOBAL_REASONING_SYSTEM.format(doc_id=state["doc_id"])

        # Use the refined query from the handoff args if provided, else fall back.
        reasoning_query = state.get("reasoning_query") or query
        section_names = state.get("section_names")
        chapter_names = state.get("chapter_names")

        scope_lines: list[str] = [f"Query: {reasoning_query}"]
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
        msgs_to_send = initial[1:]  # skip RemoveMessage — it's only for the reducer
    else:
        initial = []
        msgs_to_send = sanitize_tool_messages(_trim_messages_for_context(msgs))

    llm = get_llm("heavy")
    llm_with_tools = llm.bind_tools(GLOBAL_REASONING_AGENT_TOOLS)

    sem = get_semaphore()
    async with sem:
        response: AIMessage = await llm_invoke(llm_with_tools, msgs_to_send)

    logger.info(
        "global_reasoning_agent: tool_calls=%d",
        len(getattr(response, "tool_calls", []) or []),
    )

    updates: dict = {"global_reasoning_messages": initial + [response]}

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


def route_after_global_reasoning_agent(state: GlobalReasoningState) -> str:
    """
    Routes to global_reasoning_tools when the last AIMessage has pending tool
    calls, otherwise to END (agent produced its final text answer).
    """
    msgs = state.get("global_reasoning_messages") or []
    for msg in reversed(msgs):
        if isinstance(msg, AIMessage):
            return "global_reasoning_tools" if getattr(msg, "tool_calls", None) else END
    return END


# ---------------------------------------------------------------------------
# Subgraph builder
# ---------------------------------------------------------------------------


def build_global_reasoning_graph():
    """
    Compile the global reasoning subgraph.

    Returns a compiled StateGraph[GlobalReasoningState] ready to be added
    as a node in the parent query graph:

        parent.add_node("global_reasoning", build_global_reasoning_graph())
    """
    builder = StateGraph(GlobalReasoningState)

    builder.add_node("global_reasoning_agent", global_reasoning_agent_node)
    builder.add_node("global_reasoning_tools", global_reasoning_tool_node)

    builder.add_edge(START, "global_reasoning_agent")
    builder.add_conditional_edges(
        "global_reasoning_agent",
        route_after_global_reasoning_agent,
        {"global_reasoning_tools": "global_reasoning_tools", END: END},
    )
    builder.add_edge("global_reasoning_tools", "global_reasoning_agent")

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

global_reasoning_graph = build_global_reasoning_graph()

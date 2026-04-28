"""
Query agent node — router with handoff capability.

Acts as the primary router for the query pipeline. It classifies the incoming
query and routes to one of two specialised subgraphs, or answers directly.

Topology (parent graph):
  START → query_agent → [handoff_to_global_reasoning] → global_reasoning → query_agent
                      → [handoff_to_retrieval]         → retrieval        → query_agent
                      → [no tool calls]                → END

Handoff flow (same for both subgraphs):
  1. query_agent LLM calls a handoff tool with scope args.
  2. route_after_query_agent intercepts the call and routes to the subgraph.
  3. Subgraph runs its own ReAct loop and sets state.answer when done.
  4. Execution returns to query_agent.
  5. query_agent_node injects the subgraph result as a ToolMessage so the LLM
     can see it, then calls the LLM to finalize or loop again.
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES

import db.repositories as repo
from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.message_utils import sanitize_tool_messages
from agent.prompts import QUERY_AGENT_SYSTEM
from agent.schemas import Answer
from agent.state import QueryState
from agent.tools.handoff_tools import handoff_to_global_reasoning, handoff_to_retrieval

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool lists
# ---------------------------------------------------------------------------

# Both handoff signals are exposed to the query_agent LLM.
# All data access happens inside the respective subgraphs.
_LLM_TOOLS = [handoff_to_global_reasoning, handoff_to_retrieval]

_HANDOFF_NAMES = {"handoff_to_global_reasoning", "handoff_to_retrieval"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_toc_section(toc: dict | None) -> str:
    """
    Format the TOC document fetched from MongoDB into a readable block
    that is injected into the query agent system prompt.

    Returns an empty string when no TOC was found so the prompt placeholder
    is replaced cleanly with nothing.
    """
    if not toc or not toc.get("found") or not toc.get("entries"):
        return (
            "NOTE: No Table of Contents is available for this document. "
            "Leave section_names and chapter_names EMPTY when calling sub-agents — "
            "do NOT invent or guess any names.\n"
        )

    lines: list[str] = []

    current_chapter: str | None = None
    for entry in toc["entries"]:
        chapter = entry.get("chapter_name", "")
        section = entry.get("section_name", "")
        start = entry.get("start_page", "?")
        end = entry.get("end_page", "?")

        if chapter != current_chapter:
            lines.append(f"\n  [{chapter}]")
            current_chapter = chapter

        page_range = f"pp. {start}–{end}" if start != end else f"p. {start}"
        lines.append(f"    • {section} ({page_range})")

    lines.append("")  # trailing newline before next block
    return "\n".join(lines)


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


def _last_ai_message(messages: list) -> AIMessage | None:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg
    return None


def _is_handoff_call(msg: AIMessage) -> bool:
    """True if the AIMessage contains any handoff tool call."""
    return any(
        tc.get("name") in _HANDOFF_NAMES
        for tc in (getattr(msg, "tool_calls", None) or [])
    )


def _handoff_tool_name(msg: AIMessage) -> str | None:
    """Return the name of the first handoff tool call, or None."""
    for tc in getattr(msg, "tool_calls", None) or []:
        if tc.get("name") in _HANDOFF_NAMES:
            return tc.get("name")
    return None


def _handoff_tool_call_id(msg: AIMessage) -> str | None:
    """Return the tool_call id for the first handoff call, or None."""
    for tc in getattr(msg, "tool_calls", None) or []:
        if tc.get("name") in _HANDOFF_NAMES:
            return tc.get("id")
    return None


def _extract_handoff_args(msg: AIMessage) -> dict:
    """
    Extract scope args from whichever handoff tool the LLM called and map
    them to the correct state field names.

    handoff_to_global_reasoning → reasoning_query / section_names / chapter_names
    handoff_to_retrieval        → retrieval_query / retrieval_section_names / retrieval_chapter_names
    """
    for tc in getattr(msg, "tool_calls", None) or []:
        name = tc.get("name")
        args = tc.get("args") or {}
        if name == "handoff_to_global_reasoning":
            return {
                "reasoning_query": args.get("query") or None,
                "section_names": args.get("section_names") or None,
                "chapter_names": args.get("chapter_names") or None,
            }
        if name == "handoff_to_retrieval":
            return {
                "retrieval_query": args.get("query") or None,
                "retrieval_section_names": args.get("section_names") or None,
                "retrieval_chapter_names": args.get("chapter_names") or None,
            }
    return {}


# ---------------------------------------------------------------------------
# Query agent node
# ---------------------------------------------------------------------------


async def query_agent_node(state: QueryState) -> dict:
    """
    LangGraph node: orchestrator that handles queries directly or hands off
    to the Global Reasoning subgraph.

    Three entry scenarios:
      1. New run — fresh System + Human messages, clear stale channel.
      2. Returning from subgraph — last AIMessage was a handoff call;
         inject the subgraph result as a ToolMessage so the LLM can see it.
      3. Continuing after regular tool results — trim and call LLM.

    Sets state.answer when the LLM produces a final plain-text response.
    """
    msgs = list(state.get("query_agent_messages") or [])
    query = state["query"]

    is_new_run = not any(
        isinstance(m, HumanMessage) and query in m.content for m in msgs
    )

    if is_new_run:
        # ── Scenario 1: fresh start ───────────────────────────────────────
        toc_doc = await asyncio.to_thread(repo.get_toc, state["doc_id"])
        toc_section = _format_toc_section(toc_doc)
        logger.info(
            "query_agent: toc_found=%s entries=%d for doc_id=%s",
            bool(toc_doc and toc_doc.get("found")),
            len(toc_doc.get("entries", [])) if toc_doc else 0,
            state["doc_id"],
        )
        system_prompt = QUERY_AGENT_SYSTEM.format(
            doc_id=state["doc_id"],
            toc_section=toc_section,
        )
        initial: list = [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]
        msgs_to_send = initial[1:]  # skip RemoveMessage; only for the reducer

    else:
        last_ai = _last_ai_message(msgs)
        returning_from_subgraph = (
            last_ai is not None
            and _is_handoff_call(last_ai)
            and not any(
                isinstance(m, ToolMessage)
                and m.tool_call_id == _handoff_tool_call_id(last_ai)
                for m in msgs
            )
        )

        if returning_from_subgraph:
            # ── Scenario 2: subgraph just completed ───────────────────────
            # Inject the subgraph result as ToolMessage(s) so the LLM sees it.
            #
            # The graph routes to ONE subgraph per turn (see route_after_query_agent),
            # but the LLM can still emit multiple parallel handoff tool_calls in one
            # AIMessage. OpenAI requires every tool_call_id to have a paired
            # ToolMessage, so we must emit one per handoff: the first carries the
            # real subgraph answer, the rest carry a short de-dup notice.
            subgraph_answer = state.get("answer")
            result_text = (
                subgraph_answer.answer
                if isinstance(subgraph_answer, Answer)
                else (subgraph_answer or {}).get("answer", "No result returned.")
                if isinstance(subgraph_answer, dict)
                else "No result returned."
            )

            handoff_ids: list[str] = [
                tc.get("id")
                for tc in (getattr(last_ai, "tool_calls", None) or [])
                if tc.get("name") in _HANDOFF_NAMES and tc.get("id")
            ]

            tool_msgs: list[ToolMessage] = []
            for idx, tc_id in enumerate(handoff_ids):
                if idx == 0:
                    tool_msgs.append(
                        ToolMessage(content=result_text, tool_call_id=tc_id)
                    )
                else:
                    tool_msgs.append(
                        ToolMessage(
                            content=(
                                "[Skipped] Parallel handoff de-duplicated — only one "
                                "subgraph runs per turn. See the previous handoff "
                                "result above for the answer."
                            ),
                            tool_call_id=tc_id,
                        )
                    )

            if not tool_msgs:
                # Defensive fallback (shouldn't happen because _is_handoff_call was True).
                tool_msgs = [ToolMessage(content=result_text, tool_call_id="handoff")]

            initial = list(tool_msgs)
            msgs_to_send = sanitize_tool_messages(
                _trim_messages_for_context(msgs + tool_msgs)
            )
        else:
            # ── Scenario 3: regular tool results ─────────────────────────
            initial = []
            msgs_to_send = sanitize_tool_messages(_trim_messages_for_context(msgs))

    llm = get_llm("heavy")
    llm_with_tools = llm.bind_tools(_LLM_TOOLS)

    sem = get_semaphore()
    async with sem:
        response: AIMessage = await llm_invoke(llm_with_tools, msgs_to_send)

    logger.info(
        "query_agent: tool_calls=%s",
        [tc.get("name") for tc in (getattr(response, "tool_calls", None) or [])],
    )

    updates: dict = {"query_agent_messages": initial + [response]}

    if _is_handoff_call(response):
        # Propagate the scope args into state so GlobalReasoningState picks them up.
        updates.update(_extract_handoff_args(response))
    elif not getattr(response, "tool_calls", None):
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


def route_after_query_agent(state: QueryState) -> str:
    """
    Routes based on which handoff tool the LLM called:
      handoff_to_global_reasoning → "global_reasoning"
      handoff_to_retrieval        → "retrieval"
      no tool calls               → END
    """
    msgs = state.get("query_agent_messages") or []
    last_ai = _last_ai_message(msgs)
    if last_ai is None:
        return END

    name = _handoff_tool_name(last_ai)
    if name == "handoff_to_global_reasoning":
        return "global_reasoning"
    if name == "handoff_to_retrieval":
        return "retrieval"

    return END

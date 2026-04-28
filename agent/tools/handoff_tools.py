"""
Handoff tools — routing signals for the query agent.

These are fake tools that the query_agent calls to signal the graph to
route to a subgraph. They are bound to the LLM via bind_tools() so the
LLM can call them, but they are NOT registered in any ToolNode — the
routing function intercepts the tool call and redirects execution before
the ToolNode is ever invoked.

The subgraph's result is injected back as a ToolMessage when query_agent
is re-invoked after the subgraph completes.
"""

from typing import Optional

from langchain_core.tools import tool


SCOPE_ARGS_DOC = """\
    Args:
        query: The specific question or task for the target agent.
               Rephrase the user's question here if needed to make it more precise.
        section_names: Optional list of section names to scope the analysis to.
                       If None, all sections in the document are considered.
                       Example: ["Chairman's Message", "Financial Statements"]
        chapter_names: Optional list of chapter names to scope the analysis to.
                       If None, all chapters in the document are considered.
                       Example: ["Integrated Report", "Annual Financial Statements"]
"""


@tool
def handoff_to_global_reasoning(
    query: str,
    section_names: Optional[list[str]] = None,
    chapter_names: Optional[list[str]] = None,
) -> str:
    """
    Hand off this query to the Global Reasoning Agent for deep multi-hop analysis
    over structured MongoDB summaries (section/chapter/entity/risk data).

    Best for ABSTRACT, SYNTHETIC questions with NO specific named entity:
    - "What are the key themes / strategic priorities / overall risks?"
    - "Summarize the report" / "What decisions were made overall?"
    - Thematic comparisons across chapters that do not pivot on a specific term
    - Multi-hop reasoning over pre-computed claims, contradictions, or
      cross-section relationships that does not require verbatim text

    Do NOT call this when the question names a specific metric, KPI, ratio,
    person, product, regulation, or standard (e.g. "Net Interest Margin",
    "Basel III", "iMobile Pay"), or asks to trace / locate / find mentions
    of something, or wants specific numbers, dates, quotes, or page refs.
    Use handoff_to_retrieval for those — hybrid search is purpose-built to
    locate named terminology with page references that the pre-computed
    summaries often drop during aggregation.

    Args:
        query: The specific reasoning task for the Global Reasoning Agent.
        section_names: Optional sections to scope analysis to (None = all sections).
        chapter_names: Optional chapters to scope analysis to (None = all chapters).

    Returns: acknowledgement (ignored — routing is handled by the graph).
    """
    return "Handing off to Global Reasoning Agent."


@tool
def handoff_to_retrieval(
    query: str,
    section_names: Optional[list[str]] = None,
    chapter_names: Optional[list[str]] = None,
) -> str:
    """
    Hand off this query to the Retrieval Agent for hybrid RAG search over the
    original document text (dense + BM42 sparse vector search in Qdrant with
    RRF fusion).

    Best when the question contains ANY of these signals — even if it sounds
    document-wide or analytical:
    - A specific named term, metric, KPI, ratio, person, product, regulation,
      or standard (e.g. "Net Interest Margin", "CET-1", "Basel III",
      "iMobile Pay", "Provision Coverage Ratio").
    - "Trace / find / locate / where is X mentioned / how is X discussed /
      all mentions of X" — needle-in-the-haystack queries across the document.
    - A specific number, percentage, date, amount, or verbatim wording.
    - A request for page references, exact passages, or direct quotes.

    Hybrid search excels at locating exact terminology with page references,
    which the pre-computed summaries often drop during aggregation. PREFER
    this tool over handoff_to_global_reasoning whenever a specific named
    entity is in the question, regardless of whether the question sounds
    analytical.

    Do NOT call this for purely abstract questions with no named entity
    (e.g. "What are the strategic priorities?", "Compare the tone of two
    chapters") — use handoff_to_global_reasoning for those.

    Args:
        query: The search query to run against the document's vector index.
               Include the named term verbatim so BM42 can match it.
        section_names: Optional section name hints to guide the search scope.
        chapter_names: Optional chapter name hints to guide the search scope.

    Returns: acknowledgement (ignored — routing is handled by the graph).
    """
    return "Handing off to Retrieval Agent."

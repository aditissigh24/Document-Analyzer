"""
"Done" signal tools for each query-pipeline agent.

Each agent gets exactly one submit_*_result tool that it calls ONCE when it
has gathered enough information to formulate its answer.  The step_dispatcher
reads the tool-call arguments from the agent's message channel to extract the
Answer without a second LLM parse — the same pattern used by submit_toc_result
in segmentation_only.py.

Usage per agent:
  SummarizationAgent     → submit_summary_result
  ComparativeAgent       → submit_comparison_result
  ExtractionAgent        → submit_extraction_result
  ConsistencyCheckerAgent → submit_contradictions_result
  GlobalReasoningAgent   → submit_open_question_result
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def submit_summary_result(
    answer: str,
    citations: list[dict] | None = None,
    confidence: float = 0.95,
) -> str:
    """
    Call this tool ONCE when you have gathered the summary and are ready to
    submit your final answer. Do NOT call any other tools after this.

    Args:
        answer:     The complete summary text to return to the user.
        citations:  Optional list of citation dicts, each with keys:
                    section_heading (str) and page_range (list[int] or null).
        confidence: Confidence score between 0.0 and 1.0 (default 0.95).

    Returns:
        Acknowledgement string (ignored by the graph; args are what matter).
    """
    return f"Summary submitted: {len(answer)} chars, confidence={confidence}"


@tool
def submit_comparison_result(
    answer: str,
    citations: list[dict] | None = None,
    confidence: float = 0.90,
) -> str:
    """
    Call this tool ONCE when you have completed the comparison and are ready to
    submit your final answer. Do NOT call any other tools after this.

    Args:
        answer:     The complete comparison text to return to the user.
        citations:  Optional list of citation dicts, each with keys:
                    section_heading (str) and page_range (list[int] or null).
        confidence: Confidence score between 0.0 and 1.0 (default 0.90).

    Returns:
        Acknowledgement string (ignored by the graph; args are what matter).
    """
    return f"Comparison submitted: {len(answer)} chars, confidence={confidence}"


@tool
def submit_extraction_result(
    answer: str,
    citations: list[dict] | None = None,
    confidence: float = 0.90,
) -> str:
    """
    Call this tool ONCE when you have finished extracting entities or risks and
    are ready to submit your final answer. Do NOT call any other tools after this.

    Args:
        answer:     The formatted extraction result to return to the user.
        citations:  Optional list of citation dicts, each with keys:
                    section_heading (str) and page_range (list[int] or null).
        confidence: Confidence score between 0.0 and 1.0 (default 0.90).

    Returns:
        Acknowledgement string (ignored by the graph; args are what matter).
    """
    return f"Extraction submitted: {len(answer)} chars, confidence={confidence}"


@tool
def submit_contradictions_result(
    answer: str,
    citations: list[dict] | None = None,
    confidence: float = 1.0,
) -> str:
    """
    Call this tool ONCE when you have finished reviewing contradictions and are
    ready to submit your final answer. Do NOT call any other tools after this.

    Args:
        answer:     The formatted contradiction report to return to the user.
        citations:  Optional list of citation dicts, each with keys:
                    section_heading (str) and page_range (list[int] or null).
        confidence: Confidence score between 0.0 and 1.0 (default 1.0).

    Returns:
        Acknowledgement string (ignored by the graph; args are what matter).
    """
    return f"Contradictions submitted: {len(answer)} chars, confidence={confidence}"


@tool
def submit_open_question_result(
    answer: str,
    citations: list[dict] | None = None,
    confidence: float = 0.85,
) -> str:
    """
    Call this tool ONCE when you have finished reasoning over the document and
    are ready to submit your final answer. Do NOT call any other tools after this.

    Args:
        answer:     The complete analytical answer to return to the user.
        citations:  Optional list of citation dicts, each with keys:
                    section_heading (str) and page_range (list[int] or null).
        confidence: Confidence score between 0.0 and 1.0 (default 0.85).

    Returns:
        Acknowledgement string (ignored by the graph; args are what matter).
    """
    return f"Answer submitted: {len(answer)} chars, confidence={confidence}"

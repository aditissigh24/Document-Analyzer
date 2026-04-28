"""
LangChain @tool-decorated functions for the query-pipeline agent ToolNodes.
All data is fetched from MongoDB via db.repositories.

Per-agent tool lists at the bottom group tools by which agent uses them,
mirroring the segmentation_only pattern where toc_tool_node is wired to a
specific subset of tools.
"""

from __future__ import annotations

from langchain_core.tools import tool

import db.repositories as repo


# ---------------------------------------------------------------------------
# Core document tools (used by multiple agents)
# ---------------------------------------------------------------------------

@tool
def fetch_master_summary(doc_id: str) -> dict:
    """
    Fetch the master document summary for the given document.
    Always call this first to get the big picture before drilling into sections.

    Args:
        doc_id: The document identifier.

    Returns:
        A dict with keys: summary, top_entities, top_risks, top_decisions.
        Returns an error dict if not found.
    """
    result = repo.get_document_summary(doc_id)
    if result is None:
        return {"error": f"No master summary found for document {doc_id}"}
    result.pop("_id", None)
    return result


@tool
def list_sections(doc_id: str) -> list[dict]:
    """
    List all sections of the document with their headings and token counts.
    Use this to discover which sections exist before fetching their summaries.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of dicts with keys: section_id, heading, child_segment_ids.
    """
    sections = repo.list_section_summaries(doc_id, fields=["section_id", "heading", "child_segment_ids"])
    return sections or []


@tool
def list_chapters(doc_id: str) -> list[dict]:
    """
    List all chapters of the document with their names and child section names.
    Use this to discover which chapters exist before fetching their summaries.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of dicts with keys: chapter_id, chapter_name, child_section_names.
    """
    chapters = repo.list_chapter_summaries(
        doc_id, fields=["chapter_id", "chapter_name", "child_section_names"]
    )
    return chapters or []


@tool
def fetch_section_summary(doc_id: str, section_id: str) -> dict:
    """
    Fetch the detailed summary for a specific section of the document.

    Args:
        doc_id: The document identifier.
        section_id: The section identifier (get these from list_sections).

    Returns:
        A dict with keys: heading, summary, key_claims, entities, risks, decisions.
        Returns an error dict if not found.
    """
    result = repo.get_section_summary(doc_id, section_id)
    if result is None:
        all_sections = repo.list_section_summaries(doc_id)
        for s in all_sections:
            if section_id.lower() in s.get("heading", "").lower():
                result = s
                break
    if result is None:
        return {"error": f"Section '{section_id}' not found in document {doc_id}"}
    result.pop("_id", None)
    return result


@tool
def fetch_chapter_summary(doc_id: str, chapter_id: str) -> dict:
    """
    Fetch the detailed summary for a specific chapter of the document.

    Args:
        doc_id: The document identifier.
        chapter_id: The chapter identifier (get these from list_chapters).

    Returns:
        A dict with keys: chapter_name, summary, key_claims, entities, risks, decisions.
        Returns an error dict if not found.
    """
    result = repo.get_chapter_summary(doc_id, chapter_id)
    if result is None:
        all_chapters = repo.list_chapter_summaries(doc_id)
        for c in all_chapters:
            if chapter_id.lower() in c.get("chapter_name", "").lower():
                result = c
                break
    if result is None:
        return {"error": f"Chapter '{chapter_id}' not found in document {doc_id}"}
    result.pop("_id", None)
    return result


@tool
def fetch_segment_analysis(doc_id: str, segment_id: str) -> dict:
    """
    Fetch the deep analysis of a specific segment (sub-section) for detailed information.
    Use this when section-level summaries are insufficient for answering the question.

    Args:
        doc_id: The document identifier.
        segment_id: The segment identifier.

    Returns:
        A dict with keys: summary, key_entities, key_claims, decisions, risks, topics, sentiment.
        Returns an error dict if not found.
    """
    result = repo.get_segment_analysis(doc_id, segment_id)
    if result is None:
        return {"error": f"Segment analysis for '{segment_id}' not found in document {doc_id}"}
    result.pop("_id", None)
    return result


# ---------------------------------------------------------------------------
# Entity tools
# ---------------------------------------------------------------------------

@tool
def fetch_entities(doc_id: str, entity_types: list[str] | None = None) -> list[dict]:
    """
    Fetch all extracted entities from the document, optionally filtered by type.

    Args:
        doc_id: The document identifier.
        entity_types: Optional list of types to filter by.
                      Valid types: person, organization, location, date, metric, other.
                      If None, returns all entities.

    Returns:
        A list of dicts with keys: name, type, context.
    """
    return repo.get_all_entities(doc_id, types=entity_types)


@tool
def fetch_top_entities(doc_id: str) -> list[dict]:
    """
    Fetch the top (most important) entities from the master document summary.
    Faster than fetch_entities for document-scope extraction questions.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of dicts with keys: name, type, context.
    """
    return repo.get_top_entities(doc_id)


@tool
def fetch_entities_for_sections(doc_id: str, section_ids: list[str]) -> list[dict]:
    """
    Fetch entities extracted specifically from the given sections.

    Args:
        doc_id: The document identifier.
        section_ids: List of section identifiers to gather entities from.

    Returns:
        A deduplicated list of entity dicts with keys: name, type, context.
    """
    return repo.get_entities_for_sections(doc_id, section_ids)


@tool
def fetch_entities_for_chapters(doc_id: str, chapter_ids: list[str]) -> list[dict]:
    """
    Fetch entities extracted specifically from the given chapters.

    Args:
        doc_id: The document identifier.
        chapter_ids: List of chapter identifiers to gather entities from.

    Returns:
        A deduplicated list of entity dicts with keys: name, type, context.
    """
    return repo.get_entities_for_chapters(doc_id, chapter_ids)


# ---------------------------------------------------------------------------
# Risk tools
# ---------------------------------------------------------------------------

@tool
def fetch_risks(doc_id: str) -> list[str]:
    """
    Fetch all identified risks from across the entire document.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of risk description strings.
    """
    return repo.get_all_risks(doc_id)


@tool
def fetch_top_risks(doc_id: str) -> list[str]:
    """
    Fetch the top (most critical) risks from the master document summary.
    Faster than fetch_risks for document-scope risk questions.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of risk description strings.
    """
    return repo.get_top_risks(doc_id)


@tool
def fetch_risks_for_sections(doc_id: str, section_ids: list[str]) -> list[str]:
    """
    Fetch risks identified specifically within the given sections.

    Args:
        doc_id: The document identifier.
        section_ids: List of section identifiers to gather risks from.

    Returns:
        A deduplicated list of risk description strings.
    """
    return repo.get_risks_for_sections(doc_id, section_ids)


@tool
def fetch_risks_for_chapters(doc_id: str, chapter_ids: list[str]) -> list[str]:
    """
    Fetch risks identified specifically within the given chapters.

    Args:
        doc_id: The document identifier.
        chapter_ids: List of chapter identifiers to gather risks from.

    Returns:
        A deduplicated list of risk description strings.
    """
    return repo.get_risks_for_chapters(doc_id, chapter_ids)


# ---------------------------------------------------------------------------
# Contradiction tool
# ---------------------------------------------------------------------------

@tool
def fetch_contradictions(doc_id: str) -> list[dict]:
    """
    Fetch all detected contradictions and inconsistencies in the document.

    Args:
        doc_id: The document identifier.

    Returns:
        A list of dicts with keys: claim_a, claim_b, section_a, section_b, explanation, severity.
    """
    results = repo.get_contradictions(doc_id)
    for r in results:
        r.pop("_id", None)
    return results


# ---------------------------------------------------------------------------
# Per-agent tool lists
# Each list is passed to the corresponding ToolNode in query_agents.py
# ---------------------------------------------------------------------------

SUMMARIZATION_TOOLS = [
    fetch_master_summary,
    list_sections,
    list_chapters,
    fetch_section_summary,
    fetch_chapter_summary,
]

COMPARATIVE_TOOLS = [
    list_sections,
    list_chapters,
    fetch_section_summary,
    fetch_chapter_summary,
]

EXTRACTION_TOOLS = [
    fetch_entities,
    fetch_top_entities,
    fetch_entities_for_sections,
    fetch_entities_for_chapters,
    fetch_risks,
    fetch_top_risks,
    fetch_risks_for_sections,
    fetch_risks_for_chapters,
]

CONSISTENCY_TOOLS = [
    fetch_contradictions,
]

GLOBAL_REASONING_TOOLS = [
    fetch_master_summary,
    list_sections,
    list_chapters,
    fetch_section_summary,
    fetch_chapter_summary,
    fetch_segment_analysis,
    fetch_entities,
    fetch_top_entities,
    fetch_risks,
    fetch_top_risks,
    fetch_contradictions,
]

ALL_MONGO_TOOLS = GLOBAL_REASONING_TOOLS

# All tools available to the unified query agent (superset of all per-agent lists).
# Includes the four section/chapter-scoped entity/risk tools that GlobalReasoningAgent
# previously lacked.
QUERY_AGENT_TOOLS = [
    fetch_master_summary,
    list_sections,
    list_chapters,
    fetch_section_summary,
    fetch_chapter_summary,
    fetch_segment_analysis,
    fetch_entities,
    fetch_top_entities,
    fetch_entities_for_sections,
    fetch_entities_for_chapters,
    fetch_risks,
    fetch_top_risks,
    fetch_risks_for_sections,
    fetch_risks_for_chapters,
    fetch_contradictions,
]

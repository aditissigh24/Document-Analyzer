"""
Chapter-level MongoDB tools for the Global Reasoning Agent.

Each tool is a thin wrapper over a db.repositories helper so that all
Mongo connection/projection logic stays in one place.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from db.repositories import (
    fetch_chapter_entities,
    fetch_chapter_overview,
    fetch_chapter_risks,
)


@tool
def get_chapter_risks(
    doc_id: str,
    chapter_names: Optional[list[str]] = None,
) -> list[dict]:
    """
    Retrieve risks identified at the chapter level of a document.
    Chapter-level risks are aggregated and broader than section-level risks.
    Use this for a high-level risk picture; use get_section_risks for granular details.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        chapter_names: List of chapter names to fetch risks from.
                       If None or empty, risks from ALL chapters are returned.

    Returns:
        List of dicts with 'chapter_name' and 'risks'.

    Example use cases:
        - "What are the overall risks in the Financial Statements chapter?"
        - "Give me a risk summary across all chapters."
        - "Are there any risks flagged in the Integrated Report chapter?"
    """
    return fetch_chapter_risks(doc_id, chapter_names)


@tool
def get_chapter_entities(
    doc_id: str,
    chapter_names: Optional[list[str]] = None,
    entity_type: Optional[str] = None,
) -> list[dict]:
    """
    Retrieve entities mentioned at the chapter level of a document.
    Chapter-level entities are consolidated across all sections within the chapter.
    Use this for a broad entity picture; use get_section_entities for section-specific details.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        chapter_names: List of chapter names to fetch entities from.
                       If None or empty, entities from ALL chapters are returned.
        entity_type: Optional filter to narrow down entity type.
                     Allowed values: 'person', 'organization', 'metric', 'date', 'other'.
                     If None, all entity types are returned.

    Returns:
        List of dicts with 'chapter_name' and 'entities'.

    Example use cases:
        - "Which organizations are involved across all chapters?"
        - "Who are all the people mentioned in the Financial Statements chapter?"
        - "What key metrics appear in the Integrated Report?"
    """
    return fetch_chapter_entities(doc_id, chapter_names, entity_type)


@tool
def get_chapter_overview(
    doc_id: str,
    chapter_names: Optional[list[str]] = None,
) -> list[dict]:
    """
    Retrieve a high-level overview of chapters including their summary, key claims,
    decisions, contradictions, and the list of sections they contain.
    Use this as the starting point when you don't know which section to drill into,
    or when you need a chapter-level understanding before going deeper.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        chapter_names: List of chapter names to fetch from.
                       If None or empty, overview of ALL chapters is returned.

    Returns:
        List of dicts with 'chapter_name', 'summary', 'key_claims',
        'decisions', 'contradictions', and 'child_section_names'.

    Example use cases:
        - "What is the Financial Statements chapter about?"
        - "What decisions were made in the Integrated Report chapter?"
        - "Are there any contradictions flagged in any chapter?"
        - "What sections does the Financial Statements chapter contain?"
        - "Give me a full overview of the document at chapter level."
    """
    return fetch_chapter_overview(doc_id, chapter_names)

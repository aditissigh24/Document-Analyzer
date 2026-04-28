"""
Section-level MongoDB tools for the Global Reasoning Agent.

Each tool is a thin wrapper over a db.repositories helper so that all
Mongo connection/projection logic stays in one place.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from db.repositories import (
    fetch_section_claims_and_summary,
    fetch_section_entities,
    fetch_section_risks,
)


@tool
def get_section_risks(
    doc_id: str,
    section_names: Optional[list[str]] = None,
) -> list[dict]:
    """
    Retrieve risks identified in sections of a document.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        section_names: List of section names to fetch risks from.
                       If None or empty, risks from ALL sections are returned.

    Returns:
        List of dicts with 'section_name', 'chapter_name', and 'risks'.

    Example use cases:
        - "What are the risks in the Financial Statements section?"
        - "List all risks across the entire document."
        - "What operational risks are mentioned in the Chairman's message?"
    """
    return fetch_section_risks(doc_id, section_names)


@tool
def get_section_entities(
    doc_id: str,
    section_names: Optional[list[str]] = None,
    entity_type: Optional[str] = None,
) -> list[dict]:
    """
    Retrieve entities mentioned in sections of a document.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        section_names: List of section names to fetch entities from.
                       If None or empty, entities from ALL sections are returned.
        entity_type: Optional filter to narrow down entity type.
                     Allowed values: 'person', 'organization', 'metric', 'date', 'other'.
                     If None, all entity types are returned.

    Returns:
        List of dicts with 'section_name', 'chapter_name', and 'entities'.

    Example use cases:
        - "Who are the key people mentioned in the Chairman's message?"
        - "Which organizations are referenced across the document?"
        - "What metrics are mentioned in the Financial Statements section?"
        - "List all entities across the entire document."
    """
    return fetch_section_entities(doc_id, section_names, entity_type)


@tool
def get_section_claims_and_summary(
    doc_id: str,
    section_names: Optional[list[str]] = None,
) -> list[dict]:
    """
    Retrieve the summary, key claims, and decisions from sections of a document.
    Use this when you need to understand what a section is about, what it concludes,
    or what decisions were made.

    Args:
        doc_id: The document ID to query. Always provided programmatically.
        section_names: List of section names to fetch from.
                       If None or empty, data from ALL sections is returned.

    Returns:
        List of dicts with 'section_name', 'chapter_name', 'summary', 'key_claims', and 'decisions'.

    Example use cases:
        - "Summarize the Chairman's message."
        - "What are the key claims made in the Financial Statements?"
        - "What decisions were taken as mentioned in the Integrated Report?"
        - "Give me an overview of all sections in the document."
    """
    return fetch_section_claims_and_summary(doc_id, section_names)

"""
MongoDB repository layer — single source of truth for all DB access.

Collections (all scoped under a single database per config):
  documents          — one doc per PDF; tracks status + metadata
  pages              — one doc per page; raw_text, cleaned_text, confidence
  toc                — one doc per PDF; stores the extracted Table of Contents entries
  segments           — logical document segments built by segmentation_node
  segment_analyses   — per-segment structured analysis from local_analysis_node
                       Shape (SegmentAnalysisRecord): doc_id, segment_id (ObjectId str,
                       upsert key), seg_id, section_name, chapter_name, pages, token_count,
                       summary, key_entities, key_claims, decisions, risks, contradictions,
                       topics, sentiment
  section_summaries  — section-level aggregated summaries
  chapter_summaries  — chapter-level aggregated summaries
  document_summaries — single master summary per document
  contradictions     — cross-segment contradiction pairs
  runs               — per-run execution metrics

All functions are synchronous (called from asyncio via run_in_executor or
directly from async nodes which is fine for quick Mongo ops).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from bson import ObjectId
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection

from config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _client() -> MongoClient:
    return MongoClient(settings.mongo_uri)


def _db():
    return _client()[settings.mongo_db_name]


def _col(name: str) -> Collection:
    return _db()[name]


def _project(fields: list[str] | None) -> dict | None:
    if not fields:
        return None
    proj = {f: 1 for f in fields}
    if "_id" not in fields:
        proj["_id"] = 0
    return proj


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

def upsert_document(
    doc_id: str,
    pdf_path: str,
    page_count: int = 0,
    status: str = "INGESTING",
) -> None:
    _col("documents").update_one(
        {"doc_id": doc_id},
        {"$set": {
            "doc_id": doc_id,
            "pdf_path": pdf_path,
            "page_count": page_count,
            "status": status,
        }},
        upsert=True,
    )


def set_document_status(doc_id: str, status: str) -> None:
    _col("documents").update_one(
        {"doc_id": doc_id},
        {"$set": {"status": status}},
        upsert=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def upsert_page(
    doc_id: str,
    page_num: int,
    raw_text: str,
    ocr_used: bool,
    confidence: float,
) -> None:
    _col("pages").update_one(
        {"doc_id": doc_id, "page_num": page_num},
        {"$set": {
            "doc_id": doc_id,
            "page_num": page_num,
            "raw_text": raw_text,
            "ocr_used": ocr_used,
            "confidence": confidence,
        }},
        upsert=True,
    )


def update_page_cleaned_text(doc_id: str, page_num: int, cleaned_text: str) -> None:
    _col("pages").update_one(
        {"doc_id": doc_id, "page_num": page_num},
        {"$set": {"cleaned_text": cleaned_text}},
        upsert=True,
    )


def get_pages(doc_id: str, fields: list[str] | None = None) -> list[dict]:
    proj = _project(fields)
    cursor = _col("pages").find({"doc_id": doc_id}, proj).sort("page_num", 1)
    return list(cursor)


# ---------------------------------------------------------------------------
# TOC
# ---------------------------------------------------------------------------

def upsert_toc(doc_id: str, found: bool, entries: list[dict]) -> None:
    """
    Persist the extracted Table of Contents for a document.

    Stored as a single document keyed by doc_id in the `toc` collection.
    Each entry dict has: chapter_name, section_name, start_page, end_page.
    `found` is False when the LLM could not locate a TOC (entries will be []).
    """
    _col("toc").update_one(
        {"doc_id": doc_id},
        {"$set": {
            "doc_id": doc_id,
            "found": found,
            "entries": entries,
            "entry_count": len(entries),
        }},
        upsert=True,
    )


def get_toc(doc_id: str) -> dict | None:
    return _col("toc").find_one({"doc_id": doc_id}, {"_id": 0})


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------

def insert_segment(doc_id: str, seg: dict) -> str:
    """
    Upsert a segment by (doc_id, seg_id). MongoDB auto-generates _id.
    Returns str(_id) so the agent state can track which segments were created.

    Note: seg_id is globally unique per chunk (e.g. "s_000", "s_001", ...) so
    every chunk gets its own MongoDB document. Falling back to section_name as
    the upsert key would collide across all chunks of the same TOC section.
    """
    doc = dict(seg)
    doc["doc_id"] = doc_id

    seg_id = doc.get("seg_id", "")
    if not seg_id:
        # Defensive fallback: should never happen because _to_mongo_shape always sets it
        section_name = doc.get("section_name", "")
        logger.warning(
            "insert_segment called without seg_id (doc_id=%s, section_name=%s) — "
            "falling back to section_name upsert key", doc_id, section_name,
        )
        filter_q = {"doc_id": doc_id, "section_name": section_name}
    else:
        filter_q = {"doc_id": doc_id, "seg_id": seg_id}

    result = _col("segments").update_one(
        filter_q,
        {"$set": doc},
        upsert=True,
    )

    if result.upserted_id is not None:
        return str(result.upserted_id)

    # Document already existed — fetch its _id
    existing = _col("segments").find_one(filter_q, {"_id": 1})
    return str(existing["_id"])


def get_segment(doc_id: str, segment_id: str) -> dict | None:
    doc = _col("segments").find_one(
        {"_id": ObjectId(segment_id), "doc_id": doc_id},
        {"_id": 0},
    )
    return doc


def get_segments(doc_id: str, fields: list[str] | None = None) -> list[dict]:
    proj = _project(fields)
    cursor = _col("segments").find({"doc_id": doc_id}, proj)
    return list(cursor)


# ---------------------------------------------------------------------------
# Segment analyses
# ---------------------------------------------------------------------------

def upsert_segment_analysis(doc_id: str, segment_id: str, analysis: dict) -> None:
    doc = dict(analysis)
    doc["doc_id"] = doc_id
    doc["segment_id"] = segment_id
    _col("segment_analyses").update_one(
        {"doc_id": doc_id, "segment_id": segment_id},
        {"$set": doc},
        upsert=True,
    )


def get_segment_analysis(doc_id: str, segment_id: str) -> dict | None:
    return _col("segment_analyses").find_one(
        {"doc_id": doc_id, "segment_id": segment_id},
        {"_id": 0},
    )


def get_all_analyses(doc_id: str, fields: list[str] | None = None) -> list[dict]:
    proj = _project(fields)
    cursor = _col("segment_analyses").find({"doc_id": doc_id}, proj)
    return list(cursor)


# ---------------------------------------------------------------------------
# Section summaries
# ---------------------------------------------------------------------------

def upsert_section_summary(doc_id: str, section_id: str, data: dict) -> None:
    doc = dict(data)
    doc["doc_id"] = doc_id
    doc["section_id"] = section_id
    _col("section_summaries").update_one(
        {"doc_id": doc_id, "section_id": section_id},
        {"$set": doc},
        upsert=True,
    )


def get_section_summary(doc_id: str, section_id: str) -> dict | None:
    return _col("section_summaries").find_one(
        {"doc_id": doc_id, "section_id": section_id},
        {"_id": 0},
    )


def list_section_summaries(doc_id: str, fields: list[str] | None = None) -> list[dict]:
    proj = _project(fields)
    cursor = _col("section_summaries").find({"doc_id": doc_id}, proj)
    return list(cursor)


# ---------------------------------------------------------------------------
# Chapter summaries
# ---------------------------------------------------------------------------

def upsert_chapter_summary(doc_id: str, chapter_id: str, data: dict) -> None:
    doc = dict(data)
    doc["doc_id"] = doc_id
    doc["chapter_id"] = chapter_id
    _col("chapter_summaries").update_one(
        {"doc_id": doc_id, "chapter_id": chapter_id},
        {"$set": doc},
        upsert=True,
    )


def get_chapter_summary(doc_id: str, chapter_id: str) -> dict | None:
    return _col("chapter_summaries").find_one(
        {"doc_id": doc_id, "chapter_id": chapter_id},
        {"_id": 0},
    )


def list_chapter_summaries(doc_id: str, fields: list[str] | None = None) -> list[dict]:
    proj = _project(fields)
    cursor = _col("chapter_summaries").find({"doc_id": doc_id}, proj)
    return list(cursor)


# ---------------------------------------------------------------------------
# Global Reasoning query helpers — section-level
# ---------------------------------------------------------------------------

def fetch_section_risks(
    doc_id: str,
    section_names: list[str] | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if section_names:
        q["section_name"] = {"$in": section_names}
    proj = {"_id": 0, "section_name": 1, "chapter_name": 1, "risks": 1}
    return [r for r in _col("section_summaries").find(q, proj) if r.get("risks")]


def fetch_section_entities(
    doc_id: str,
    section_names: list[str] | None = None,
    entity_type: str | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if section_names:
        q["section_name"] = {"$in": section_names}
    proj = {"_id": 0, "section_name": 1, "chapter_name": 1, "entities": 1}
    results = list(_col("section_summaries").find(q, proj))
    if entity_type:
        for doc in results:
            if "entities" in doc:
                doc["entities"] = [
                    e for e in doc["entities"]
                    if e.get("type", "").lower() == entity_type.lower()
                ]
    return [r for r in results if r.get("entities")]


def fetch_section_claims_and_summary(
    doc_id: str,
    section_names: list[str] | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if section_names:
        q["section_name"] = {"$in": section_names}
    proj = {
        "_id": 0,
        "section_name": 1,
        "chapter_name": 1,
        "summary": 1,
        "key_claims": 1,
        "decisions": 1,
    }
    return list(_col("section_summaries").find(q, proj))


# ---------------------------------------------------------------------------
# Global Reasoning query helpers — chapter-level
# ---------------------------------------------------------------------------

def fetch_chapter_risks(
    doc_id: str,
    chapter_names: list[str] | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if chapter_names:
        q["chapter_name"] = {"$in": chapter_names}
    proj = {"_id": 0, "chapter_name": 1, "risks": 1}
    return [r for r in _col("chapter_summaries").find(q, proj) if r.get("risks")]


def fetch_chapter_entities(
    doc_id: str,
    chapter_names: list[str] | None = None,
    entity_type: str | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if chapter_names:
        q["chapter_name"] = {"$in": chapter_names}
    proj = {"_id": 0, "chapter_name": 1, "entities": 1}
    results = list(_col("chapter_summaries").find(q, proj))
    if entity_type:
        for doc in results:
            if "entities" in doc:
                doc["entities"] = [
                    e for e in doc["entities"]
                    if e.get("type", "").lower() == entity_type.lower()
                ]
    return [r for r in results if r.get("entities")]


def fetch_chapter_overview(
    doc_id: str,
    chapter_names: list[str] | None = None,
) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if chapter_names:
        q["chapter_name"] = {"$in": chapter_names}
    proj = {
        "_id": 0,
        "chapter_name": 1,
        "summary": 1,
        "key_claims": 1,
        "decisions": 1,
        "contradictions": 1,
        "child_section_names": 1,
    }
    return list(_col("chapter_summaries").find(q, proj))


# ---------------------------------------------------------------------------
# Document master summary
# ---------------------------------------------------------------------------

def upsert_document_summary(doc_id: str, data: dict) -> None:
    doc = dict(data)
    doc["doc_id"] = doc_id
    _col("document_summaries").update_one(
        {"doc_id": doc_id},
        {"$set": doc},
        upsert=True,
    )


def get_document_summary(doc_id: str) -> dict | None:
    return _col("document_summaries").find_one(
        {"doc_id": doc_id},
        {"_id": 0},
    )


# ---------------------------------------------------------------------------
# Contradictions
# ---------------------------------------------------------------------------

def insert_contradictions(doc_id: str, contradictions: list[dict]) -> int:
    """Insert contradiction docs; returns count inserted."""
    if not contradictions:
        return 0
    docs = [dict(c, doc_id=doc_id) for c in contradictions]
    result = _col("contradictions").insert_many(docs)
    return len(result.inserted_ids)


def get_contradictions(doc_id: str) -> list[dict]:
    cursor = _col("contradictions").find({"doc_id": doc_id}, {"_id": 0})
    return list(cursor)


# ---------------------------------------------------------------------------
# Aggregated entity / risk / decision accessors
# (pulled from section_summaries and document_summaries)
# ---------------------------------------------------------------------------

def get_all_entities(doc_id: str, types: list[str] | None = None) -> list[dict]:
    """Aggregate entities from all section summaries + document summary."""
    entities: list[dict] = []

    for section in list_section_summaries(doc_id, fields=["entities"]):
        for e in section.get("entities", []):
            if types is None or e.get("type") in types:
                entities.append(e)

    doc_sum = get_document_summary(doc_id)
    if doc_sum:
        for e in doc_sum.get("top_entities", []):
            if types is None or e.get("type") in types:
                entities.append(e)

    # Deduplicate by name
    seen: set[str] = set()
    unique: list[dict] = []
    for e in entities:
        key = e.get("name", "")
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def get_all_risks(doc_id: str) -> list[str]:
    """Aggregate risk strings from all section summaries + document summary."""
    risks: list[str] = []
    for section in list_section_summaries(doc_id, fields=["risks"]):
        risks.extend(section.get("risks", []))
    doc_sum = get_document_summary(doc_id)
    if doc_sum:
        risks.extend(doc_sum.get("top_risks", []))
    return list(dict.fromkeys(risks))  # deduplicate preserving order


def get_all_decisions(doc_id: str) -> list[str]:
    """Aggregate decision strings from all section summaries + document summary."""
    decisions: list[str] = []
    for section in list_section_summaries(doc_id, fields=["decisions"]):
        decisions.extend(section.get("decisions", []))
    doc_sum = get_document_summary(doc_id)
    if doc_sum:
        decisions.extend(doc_sum.get("top_decisions", []))
    return list(dict.fromkeys(decisions))


# ---------------------------------------------------------------------------
# Scoped risk / entity accessors
# (targeted fetches for specific sections or chapters)
# ---------------------------------------------------------------------------

def _dedupe_entities(entities: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for e in entities:
        key = e.get("name", "")
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def get_risks_for_sections(doc_id: str, section_ids: list[str]) -> list[str]:
    """Return deduplicated risks from the given section_ids only."""
    risks: list[str] = []
    for sid in section_ids:
        sec = get_section_summary(doc_id, sid)
        if sec:
            risks.extend(sec.get("risks", []))
        else:
            # Fallback: partial heading match
            for s in list_section_summaries(doc_id, fields=["section_id", "heading", "risks"]):
                if sid.lower() in s.get("heading", "").lower():
                    risks.extend(s.get("risks", []))
                    break
    return list(dict.fromkeys(risks))


def get_entities_for_sections(
    doc_id: str, section_ids: list[str], types: list[str] | None = None
) -> list[dict]:
    """Return deduplicated entities from the given section_ids only."""
    entities: list[dict] = []
    for sid in section_ids:
        sec = get_section_summary(doc_id, sid)
        if sec:
            for e in sec.get("entities", []):
                if types is None or e.get("type") in types:
                    entities.append(e)
        else:
            for s in list_section_summaries(doc_id, fields=["section_id", "heading", "entities"]):
                if sid.lower() in s.get("heading", "").lower():
                    for e in s.get("entities", []):
                        if types is None or e.get("type") in types:
                            entities.append(e)
                    break
    return _dedupe_entities(entities)


def get_risks_for_chapters(doc_id: str, chapter_ids: list[str]) -> list[str]:
    """Return deduplicated risks from the given chapter_ids only."""
    risks: list[str] = []
    for cid in chapter_ids:
        chap = get_chapter_summary(doc_id, cid)
        if chap:
            risks.extend(chap.get("risks", []))
        else:
            # Fallback: partial chapter_name match
            for c in list_chapter_summaries(doc_id, fields=["chapter_id", "chapter_name", "risks"]):
                if cid.lower() in c.get("chapter_name", "").lower():
                    risks.extend(c.get("risks", []))
                    break
    return list(dict.fromkeys(risks))


def get_entities_for_chapters(
    doc_id: str, chapter_ids: list[str], types: list[str] | None = None
) -> list[dict]:
    """Return deduplicated entities from the given chapter_ids only."""
    entities: list[dict] = []
    for cid in chapter_ids:
        chap = get_chapter_summary(doc_id, cid)
        if chap:
            for e in chap.get("entities", []):
                if types is None or e.get("type") in types:
                    entities.append(e)
        else:
            for c in list_chapter_summaries(doc_id, fields=["chapter_id", "chapter_name", "entities"]):
                if cid.lower() in c.get("chapter_name", "").lower():
                    for e in c.get("entities", []):
                        if types is None or e.get("type") in types:
                            entities.append(e)
                    break
    return _dedupe_entities(entities)


def get_top_risks(doc_id: str) -> list[str]:
    """Return only the master document-level top_risks (fastest, most curated)."""
    doc_sum = get_document_summary(doc_id)
    if doc_sum:
        return doc_sum.get("top_risks", [])
    return []


def get_top_entities(doc_id: str, types: list[str] | None = None) -> list[dict]:
    """Return only the master document-level top_entities."""
    doc_sum = get_document_summary(doc_id)
    if not doc_sum:
        return []
    return [
        e for e in doc_sum.get("top_entities", [])
        if types is None or e.get("type") in types
    ]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def upsert_run(doc_id: str, run_id: str, data: dict) -> None:
    doc = dict(data)
    doc["doc_id"] = doc_id
    doc["run_id"] = run_id
    _col("runs").update_one(
        {"doc_id": doc_id, "run_id": run_id},
        {"$set": doc},
        upsert=True,
    )

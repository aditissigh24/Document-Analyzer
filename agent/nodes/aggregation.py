"""
Aggregation nodes — hierarchical map-reduce: segments → sections → chapters → document.

Each node reads from Mongo, writes aggregated summaries to Mongo, returns ids to state.

Section aggregation uses token-aware bin-packing:
  - Fetches all segment_analyses for the doc, groups by section_name.
  - Each analysis is formatted into a rich text block (summary + claims + risks + ...).
  - Blocks are greedy-packed into groups that stay under
    settings.section_aggregate_group_token_budget (default 80K tokens).
  - 1 group  → single LLM call.
  - N groups → N parallel LLM calls + 1 synthesis call to merge the partials.

Chapter aggregation mirrors section aggregation, using section_summaries as input
and settings.chapter_aggregate_group_token_budget / chapter_aggregate_concurrency.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict

from agent.llm import get_llm, llm_invoke
from agent.prompts import (
    CHAPTER_AGGREGATE_PROMPT,
    CHAPTER_SYNTHESIS_PROMPT,
    DOCUMENT_AGGREGATE_PROMPT,
    SECTION_AGGREGATE_PROMPT,
    SECTION_SYNTHESIS_PROMPT,
)
from agent.schemas import (
    ChapterSummaryResponse,
    DocumentSummaryResponse,
    SectionSummaryResponse,
)
from agent.state import AggregationAgentState
from agent.tools.text_tools import count_tokens, enforce_token_budget
from config import settings
import db.repositories as repo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section aggregation helpers
# ---------------------------------------------------------------------------


def _format_analysis_block(a: dict) -> str:
    """
    Format one segment_analysis document as a structured text block.
    Only present fields are included; empty lists are omitted.
    """
    parts: list[str] = [
        f"### Sub-section: {a.get('seg_id', a.get('segment_id', '?'))}",
        f"Summary: {a.get('summary', '')}",
    ]
    if a.get("key_claims"):
        parts.append("Claims:\n- " + "\n- ".join(a["key_claims"]))
    if a.get("risks"):
        parts.append("Risks:\n- " + "\n- ".join(a["risks"]))
    if a.get("decisions"):
        parts.append("Decisions:\n- " + "\n- ".join(a["decisions"]))
    if a.get("contradictions"):
        parts.append("Contradictions:\n- " + "\n- ".join(a["contradictions"]))
    if a.get("key_entities"):
        ents = [f"{e.get('name', '')} ({e.get('type', '')})" for e in a["key_entities"]]
        parts.append("Entities: " + ", ".join(ents))
    return "\n".join(parts)


def _pack_into_groups(
    blocks_with_tokens: list[tuple[str, int]],
    budget: int,
) -> list[list[str]]:
    """
    Greedy first-fit bin-packing.
    Keeps adding blocks to the current group until the next block would push
    it over `budget` tokens, then starts a new group.
    A single block that is itself larger than `budget` is placed alone.
    """
    groups: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for block, tok in blocks_with_tokens:
        if current and current_tokens + tok > budget:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(block)
        current_tokens += tok

    if current:
        groups.append(current)

    return groups


# ---------------------------------------------------------------------------
# Pass 1: Sections
# ---------------------------------------------------------------------------


async def _aggregate_one_section(
    doc_id: str,
    section_name: str,
    chapter_name: str | None,
    section_analyses: list[dict],
    structured_llm: object,
    sem: asyncio.Semaphore,
    budget: int,
) -> str | None:
    """
    Aggregate one section under the section-level semaphore.
    Returns the section_id on success, None if skipped or failed fatally.
    """
    section_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{section_name}"))

    # Resume check
    existing = await asyncio.to_thread(repo.get_section_summary, doc_id, section_id)
    if existing:
        logger.info("[agg_sections] Section %r already exists — skipping", section_name)
        return section_id

    if not section_analyses:
        logger.warning(
            "[agg_sections] No analyses for section %r — skipping", section_name
        )
        return None

    # Bin-pack analysis blocks by token count
    blocks_with_tokens = [
        (blk := _format_analysis_block(a), count_tokens(blk)) for a in section_analyses
    ]
    packed = _pack_into_groups(blocks_with_tokens, budget)

    child_segment_ids = [
        str(a.get("segment_id") or a.get("_id", "")) for a in section_analyses
    ]

    async with sem:
        logger.info(
            "[agg_sections] Section %r | chapter=%r | %d analyses → %d group(s) | acquired semaphore",
            section_name,
            chapter_name,
            len(section_analyses),
            len(packed),
        )
        try:
            if len(packed) == 1:
                prompt = SECTION_AGGREGATE_PROMPT.format(
                    heading=section_name,
                    segment_summaries="\n\n---\n\n".join(packed[0]),
                )
                response: SectionSummaryResponse = await llm_invoke(
                    structured_llm, prompt
                )

            else:
                logger.info(
                    "[agg_sections] Section %r: running %d partial group calls in parallel",
                    section_name,
                    len(packed),
                )
                partial_prompts = [
                    SECTION_AGGREGATE_PROMPT.format(
                        heading=section_name,
                        segment_summaries="\n\n---\n\n".join(group),
                    )
                    for group in packed
                ]
                partials: list[SectionSummaryResponse] = list(
                    await asyncio.gather(
                        *[llm_invoke(structured_llm, p) for p in partial_prompts]
                    )
                )
                logger.info(
                    "[agg_sections] Section %r: synthesizing %d partial responses",
                    section_name,
                    len(partials),
                )
                partial_text = "\n\n===\n\n".join(
                    f"Group {i + 1}:\n"
                    f"Summary: {pr.summary}\n"
                    f"Claims: {pr.key_claims}\n"
                    f"Risks: {pr.risks}\n"
                    f"Decisions: {pr.decisions}\n"
                    f"Entities: {[e.model_dump() for e in pr.entities]}\n"
                    f"Contradictions: {pr.contradictions}"
                    for i, pr in enumerate(partials)
                )
                synthesis_prompt = SECTION_SYNTHESIS_PROMPT.format(
                    heading=section_name,
                    n=len(partials),
                    partial_responses=partial_text,
                )
                response = await llm_invoke(structured_llm, synthesis_prompt)

            section_data = {
                "section_id": section_id,
                "section_name": section_name,
                "chapter_name": chapter_name,
                "summary": response.summary,
                "key_claims": response.key_claims,
                "risks": response.risks,
                "decisions": response.decisions,
                "entities": [e.model_dump() for e in response.entities],
                "contradictions": response.contradictions,
                "child_segment_ids": child_segment_ids,
            }

        except Exception as e:
            logger.error("[agg_sections] Section %r FAILED: %s", section_name, e)
            section_data = {
                "section_id": section_id,
                "section_name": section_name,
                "chapter_name": chapter_name,
                "summary": f"[Aggregation failed: {e}]",
                "key_claims": [],
                "risks": [],
                "decisions": [],
                "entities": [],
                "contradictions": [],
                "child_segment_ids": child_segment_ids,
            }

    await asyncio.to_thread(
        repo.upsert_section_summary, doc_id, section_id, section_data
    )
    logger.info(
        "[agg_sections] Section %r persisted (section_id=%s)",
        section_name,
        section_id,
    )
    return section_id


async def aggregate_sections_node(state: AggregationAgentState) -> dict:
    """
    Fetch ALL segment_analyses for the document from Mongo, group by section_name,
    then process up to `section_aggregate_concurrency` sections in parallel.
    Each section's blocks are bin-packed into 80K-token groups:
      - 1 group  → single LLM call
      - N groups → N parallel partial calls + 1 synthesis call
    Stores section_name + chapter_name (not heading) in section_summaries.
    """
    doc_id = state["doc_id"]
    budget = settings.section_aggregate_group_token_budget
    max_par = settings.section_aggregate_concurrency

    logger.info("[agg_sections] Fetching all segment analyses for doc=%s …", doc_id)
    all_analyses = await asyncio.to_thread(repo.get_all_analyses, doc_id)

    if not all_analyses:
        logger.warning(
            "[agg_sections] No segment analyses found for doc=%s — skipping", doc_id
        )
        return {"section_ids": []}

    # Group by (section_name, chapter_name) — keep chapter_name from first occurrence
    by_section: dict[str, list[dict]] = defaultdict(list)
    chapter_for: dict[str, str | None] = {}
    for a in all_analyses:
        sname = a.get("section_name", "Uncategorized")
        by_section[sname].append(a)
        if sname not in chapter_for:
            chapter_for[sname] = a.get("chapter_name")

    logger.info(
        "[agg_sections] %d analyses across %d section(s) | concurrency=%d | doc=%s",
        len(all_analyses),
        len(by_section),
        max_par,
        doc_id,
    )

    llm = get_llm("heavy")
    structured_llm = llm.with_structured_output(SectionSummaryResponse)
    sem = asyncio.Semaphore(max_par)

    results = await asyncio.gather(
        *[
            _aggregate_one_section(
                doc_id,
                section_name,
                chapter_for[section_name],
                section_analyses,
                structured_llm,
                sem,
                budget,
            )
            for section_name, section_analyses in by_section.items()
        ],
        return_exceptions=True,
    )

    section_ids: list[str] = []
    for section_name, result in zip(by_section.keys(), results):
        if isinstance(result, BaseException):
            logger.error(
                "[agg_sections] Section %r raised exception: %s", section_name, result
            )
        elif result is not None:
            section_ids.append(result)

    logger.info(
        "[agg_sections] Done — %d/%d section(s) aggregated for doc=%s",
        len(section_ids),
        len(by_section),
        doc_id,
    )
    return {"section_ids": section_ids}


# ---------------------------------------------------------------------------
# Chapter aggregation helpers
# ---------------------------------------------------------------------------


def _format_section_block(s: dict) -> str:
    """Format one section_summary dict as a structured text block for chapter aggregation."""
    parts: list[str] = [
        f"### Section: {s.get('section_name', '?')}",
        f"Summary: {s.get('summary', '')}",
    ]
    if s.get("key_claims"):
        parts.append("Claims:\n- " + "\n- ".join(s["key_claims"]))
    if s.get("risks"):
        parts.append("Risks:\n- " + "\n- ".join(s["risks"]))
    if s.get("decisions"):
        parts.append("Decisions:\n- " + "\n- ".join(s["decisions"]))
    if s.get("contradictions"):
        parts.append("Contradictions:\n- " + "\n- ".join(s["contradictions"]))
    if s.get("entities"):
        ents = [f"{e.get('name', '')} ({e.get('type', '')})" for e in s["entities"]]
        parts.append("Entities: " + ", ".join(ents))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Pass 2: Chapters
# ---------------------------------------------------------------------------


async def _aggregate_one_chapter(
    doc_id: str,
    chapter_name: str,
    section_summaries: list[dict],
    structured_llm: object,
    sem: asyncio.Semaphore,
    budget: int,
) -> str | None:
    """
    Aggregate one chapter under the chapter-level semaphore.
    Returns the chapter_id on success, None if skipped or failed fatally.
    """
    chapter_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:chapter:{chapter_name}"))

    # Resume check
    existing = await asyncio.to_thread(repo.get_chapter_summary, doc_id, chapter_id)
    if existing:
        logger.info("[agg_chapters] Chapter %r already exists — skipping", chapter_name)
        return chapter_id

    if not section_summaries:
        logger.warning(
            "[agg_chapters] No section summaries for chapter %r — skipping",
            chapter_name,
        )
        return None

    # Bin-pack section blocks by token count
    blocks_with_tokens = [
        (blk := _format_section_block(s), count_tokens(blk)) for s in section_summaries
    ]
    packed = _pack_into_groups(blocks_with_tokens, budget)

    child_section_ids = [str(s.get("section_id", "")) for s in section_summaries]
    child_section_names = [str(s.get("section_name", "")) for s in section_summaries]

    async with sem:
        logger.info(
            "[agg_chapters] Chapter %r | %d sections → %d group(s) | acquired semaphore",
            chapter_name,
            len(section_summaries),
            len(packed),
        )
        try:
            if len(packed) == 1:
                prompt = CHAPTER_AGGREGATE_PROMPT.format(
                    heading=chapter_name,
                    section_summaries="\n\n---\n\n".join(packed[0]),
                )
                response: ChapterSummaryResponse = await llm_invoke(
                    structured_llm, prompt
                )

            else:
                logger.info(
                    "[agg_chapters] Chapter %r: running %d partial group calls in parallel",
                    chapter_name,
                    len(packed),
                )
                partial_prompts = [
                    CHAPTER_AGGREGATE_PROMPT.format(
                        heading=chapter_name,
                        section_summaries="\n\n---\n\n".join(group),
                    )
                    for group in packed
                ]
                partials: list[ChapterSummaryResponse] = list(
                    await asyncio.gather(
                        *[llm_invoke(structured_llm, p) for p in partial_prompts]
                    )
                )
                logger.info(
                    "[agg_chapters] Chapter %r: synthesizing %d partial responses",
                    chapter_name,
                    len(partials),
                )
                partial_text = "\n\n===\n\n".join(
                    f"Group {i + 1}:\n"
                    f"Summary: {pr.summary}\n"
                    f"Claims: {pr.key_claims}\n"
                    f"Risks: {pr.risks}\n"
                    f"Decisions: {pr.decisions}\n"
                    f"Entities: {[e.model_dump() for e in pr.entities]}\n"
                    f"Contradictions: {pr.contradictions}"
                    for i, pr in enumerate(partials)
                )
                synthesis_prompt = CHAPTER_SYNTHESIS_PROMPT.format(
                    heading=chapter_name,
                    n=len(partials),
                    partial_responses=partial_text,
                )
                response = await llm_invoke(structured_llm, synthesis_prompt)

            chapter_data = {
                "chapter_id": chapter_id,
                "chapter_name": chapter_name,
                "summary": response.summary,
                "key_claims": response.key_claims,
                "risks": response.risks,
                "decisions": response.decisions,
                "entities": [e.model_dump() for e in response.entities],
                "contradictions": response.contradictions,
                "child_section_ids": child_section_ids,
                "child_section_names": child_section_names,
            }

        except Exception as e:
            logger.error("[agg_chapters] Chapter %r FAILED: %s", chapter_name, e)
            chapter_data = {
                "chapter_id": chapter_id,
                "chapter_name": chapter_name,
                "summary": f"[Chapter aggregation failed: {e}]",
                "key_claims": [],
                "risks": [],
                "decisions": [],
                "entities": [],
                "contradictions": [],
                "child_section_ids": child_section_ids,
                "child_section_names": child_section_names,
            }

    await asyncio.to_thread(
        repo.upsert_chapter_summary, doc_id, chapter_id, chapter_data
    )
    logger.info(
        "[agg_chapters] Chapter %r persisted (chapter_id=%s)",
        chapter_name,
        chapter_id,
    )
    return chapter_id


async def aggregate_chapters_node(state: AggregationAgentState) -> dict:
    """
    Fetch all section_summaries, group by chapter_name, then process up to
    `chapter_aggregate_concurrency` chapters in parallel.
    Each chapter's blocks are bin-packed into 80K-token groups:
      - 1 group  → single LLM call
      - N groups → N parallel partial calls + 1 synthesis call
    Stores chapter_name + child_section_ids/names + full structured fields.
    """
    doc_id = state["doc_id"]
    budget = settings.chapter_aggregate_group_token_budget
    max_par = settings.chapter_aggregate_concurrency

    logger.info("[agg_chapters] Fetching all section summaries for doc=%s …", doc_id)
    all_sections = await asyncio.to_thread(repo.list_section_summaries, doc_id)

    if not all_sections:
        logger.warning(
            "[agg_chapters] No section summaries found for doc=%s — skipping", doc_id
        )
        return {"chapter_ids": []}

    # Group by chapter_name; sections without a chapter fall into "Document"
    by_chapter: dict[str, list[dict]] = defaultdict(list)
    for s in all_sections:
        by_chapter[s.get("chapter_name") or "Document"].append(s)

    logger.info(
        "[agg_chapters] %d sections across %d chapter(s) | concurrency=%d | doc=%s",
        len(all_sections),
        len(by_chapter),
        max_par,
        doc_id,
    )

    llm = get_llm("heavy")
    structured_llm = llm.with_structured_output(ChapterSummaryResponse)
    sem = asyncio.Semaphore(max_par)

    results = await asyncio.gather(
        *[
            _aggregate_one_chapter(
                doc_id,
                chapter_name,
                section_list,
                structured_llm,
                sem,
                budget,
            )
            for chapter_name, section_list in by_chapter.items()
        ],
        return_exceptions=True,
    )

    chapter_ids: list[str] = []
    for chapter_name, result in zip(by_chapter.keys(), results):
        if isinstance(result, BaseException):
            logger.error(
                "[agg_chapters] Chapter %r raised exception: %s", chapter_name, result
            )
        elif result is not None:
            chapter_ids.append(result)

    logger.info(
        "[agg_chapters] Done — %d/%d chapter(s) aggregated for doc=%s",
        len(chapter_ids),
        len(by_chapter),
        doc_id,
    )
    return {"chapter_ids": chapter_ids}


# ---------------------------------------------------------------------------
# Pass 3: Document master
# ---------------------------------------------------------------------------


def _format_chapter_block_for_doc(c: dict) -> str:
    """
    Format one chapter_summary as a structured block for document-level aggregation.
    Includes summary, risks, decisions, and entities so the LLM can produce
    well-grounded top_* lists rather than re-extracting from prose.
    """
    parts: list[str] = [
        f"### Chapter: {c.get('chapter_name', '')}",
        f"Summary: {c.get('summary', '')}",
    ]
    if c.get("risks"):
        parts.append("Risks:\n- " + "\n- ".join(c["risks"]))
    if c.get("decisions"):
        parts.append("Decisions:\n- " + "\n- ".join(c["decisions"]))
    if c.get("entities"):
        ents = [f"{e.get('name', '')} ({e.get('type', '')})" for e in c["entities"]]
        parts.append("Entities: " + ", ".join(ents))
    return "\n".join(parts)


def _dedupe_strings(items: list[str]) -> list[str]:
    return list(dict.fromkeys(s for s in items if s))


def _dedupe_entity_dicts(entities: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for e in entities:
        key = (e.get("name") or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


async def aggregate_document_node(state: IngestionState) -> dict:
    """
    Read all chapter summaries, produce a single DocumentMasterSummary.

    The chapter summaries' structured fields (risks, decisions, entities) are
    passed to the LLM in addition to prose so it can produce reliable top_*
    lists. As a safety net, if the LLM returns empty top_risks / top_decisions
    / top_entities, we fall back to the deduplicated union from chapter + section
    summaries so downstream queries (find_risks at document scope, etc.) always
    have data to surface.
    """
    doc_id = state["doc_id"]

    # Skip if already done
    existing = repo.get_document_summary(doc_id)
    if existing:
        return {"has_master_summary": True}

    chapters = repo.list_chapter_summaries(
        doc_id,
        fields=["chapter_name", "summary", "risks", "decisions", "entities"],
    )

    used_section_fallback = False
    if not chapters:
        used_section_fallback = True
        sections = repo.list_section_summaries(
            doc_id,
            fields=["section_name", "summary", "risks", "decisions", "entities"],
        )
        chapters = [
            {
                "chapter_name": s.get("section_name", ""),
                "summary": s.get("summary", ""),
                "risks": s.get("risks", []),
                "decisions": s.get("decisions", []),
                "entities": s.get("entities", []),
            }
            for s in sections
        ]

    summaries_text = "\n\n---\n\n".join(
        _format_chapter_block_for_doc(c) for c in chapters
    )
    summaries_text = enforce_token_budget(
        summaries_text, settings.max_document_aggregate_tokens
    )

    prompt = DOCUMENT_AGGREGATE_PROMPT.format(chapter_summaries=summaries_text)

    llm = get_llm("heavy")
    structured_llm = llm.with_structured_output(DocumentSummaryResponse)

    try:
        response: DocumentSummaryResponse = await llm_invoke(structured_llm, prompt)
        summary_data = {
            "summary": response.summary,
            "top_entities": [e.model_dump() for e in response.top_entities],
            "top_risks": response.top_risks,
            "top_decisions": response.top_decisions,
        }
    except Exception as e:
        logger.error("Document aggregation failed: %s", e)
        summary_data = {
            "summary": f"[Document aggregation failed: {e}]",
            "top_entities": [],
            "top_risks": [],
            "top_decisions": [],
        }

    # Safety-net union from chapter (or section-fallback) sources so the master
    # top_* arrays are never empty when the underlying chapters/sections do
    # contain risks/decisions/entities.
    union_risks: list[str] = []
    union_decisions: list[str] = []
    union_entities: list[dict] = []
    for c in chapters:
        union_risks.extend(c.get("risks") or [])
        union_decisions.extend(c.get("decisions") or [])
        union_entities.extend(c.get("entities") or [])
    union_risks = _dedupe_strings(union_risks)
    union_decisions = _dedupe_strings(union_decisions)
    union_entities = _dedupe_entity_dicts(union_entities)

    if not summary_data.get("top_risks") and union_risks:
        logger.info(
            "[agg_document] LLM returned empty top_risks — backfilling %d risks "
            "from %s union",
            len(union_risks),
            "section" if used_section_fallback else "chapter",
        )
        summary_data["top_risks"] = union_risks
    if not summary_data.get("top_decisions") and union_decisions:
        logger.info(
            "[agg_document] LLM returned empty top_decisions — backfilling %d "
            "decisions from union",
            len(union_decisions),
        )
        summary_data["top_decisions"] = union_decisions
    if not summary_data.get("top_entities") and union_entities:
        logger.info(
            "[agg_document] LLM returned empty top_entities — backfilling %d "
            "entities from union",
            len(union_entities),
        )
        summary_data["top_entities"] = union_entities

    repo.upsert_document_summary(doc_id, summary_data)
    logger.info(
        "Document master summary written for %s | top_risks=%d, top_decisions=%d, "
        "top_entities=%d",
        doc_id,
        len(summary_data.get("top_risks", [])),
        len(summary_data.get("top_decisions", [])),
        len(summary_data.get("top_entities", [])),
    )
    return {"has_master_summary": True}

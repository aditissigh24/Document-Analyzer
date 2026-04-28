"""
Local Analysis — shared async worker for segment analysis.

_analyze_one() is the async worker that fetches a segment from Mongo,
calls the LLM, and writes the SegmentAnalysisRecord back.
Used by the analysis_agent subgraph (via run_analysis_batched_node).
"""

from __future__ import annotations

import asyncio
import logging
import time

from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.prompts import LOCAL_ANALYSIS_PROMPT
from agent.schemas import SegmentAnalysis, SegmentAnalysisRecord
import db.repositories as repo

logger = logging.getLogger(__name__)


async def _analyze_one(doc_id: str, segment_id: str) -> str | None:
    """
    Fetch one segment from Mongo, call the LLM (semaphore-throttled), write
    the SegmentAnalysisRecord to Mongo.

    Returns segment_id on success, None if the segment was not found in Mongo.
    On LLM failure a placeholder record is still written and segment_id is returned.
    All Mongo I/O is offloaded to a thread to avoid blocking the event loop.
    """
    seg = await asyncio.to_thread(repo.get_segment, doc_id, segment_id)
    if seg is None:
        logger.error("[analyze] Segment %s not found in Mongo — skipping", segment_id)
        return None

    seg_id = seg.get("seg_id", segment_id)
    heading = seg.get("section_name", "Untitled")
    token_count = seg.get("token_count", 0)
    pages = seg.get("pages", [])
    text = seg.get("text", "")

    logger.info(
        "[analyze] %s | section=%r | pages=%s | tokens=%d | waiting for semaphore…",
        seg_id,
        heading,
        pages,
        token_count,
    )

    sem = get_semaphore()
    t0 = time.monotonic()
    async with sem:
        elapsed_wait = time.monotonic() - t0
        logger.info(
            "[analyze] %s | semaphore acquired (waited %.1fs) | calling LLM…",
            seg_id,
            elapsed_wait,
        )
        llm = get_llm("heavy")
        structured_llm = llm.with_structured_output(SegmentAnalysis)
        prompt = LOCAL_ANALYSIS_PROMPT.format(heading=heading, text=text)
        t_llm = time.monotonic()
        try:
            analysis: SegmentAnalysis = await llm_invoke(structured_llm, prompt)
            elapsed_llm = time.monotonic() - t_llm
            logger.info(
                "[analyze] %s | LLM done in %.1fs | sentiment=%s | topics=%s",
                seg_id,
                elapsed_llm,
                analysis.sentiment,
                analysis.topics,
            )
            record = SegmentAnalysisRecord(
                seg_id=seg_id,
                section_name=heading,
                chapter_name=seg.get("chapter_name"),
                pages=pages,
                token_count=token_count,
                **analysis.model_dump(),
            )
        except Exception as e:
            elapsed_llm = time.monotonic() - t_llm
            logger.error(
                "[analyze] %s | LLM FAILED after %.1fs: %s",
                seg_id,
                elapsed_llm,
                e,
            )
            record = SegmentAnalysisRecord(
                seg_id=seg_id,
                section_name=heading,
                chapter_name=seg.get("chapter_name"),
                pages=pages,
                token_count=token_count,
                summary=f"[Analysis failed: {e}]",
                key_entities=[],
                key_claims=[],
                decisions=[],
                risks=[],
                contradictions=[],
                topics=[],
                sentiment="neutral",
            )

    logger.info("[analyze] %s | writing to Mongo…", seg_id)
    await asyncio.to_thread(
        repo.upsert_segment_analysis, doc_id, segment_id, record.model_dump()
    )
    logger.info("[analyze] %s | DB write done ✓", seg_id)

    return segment_id

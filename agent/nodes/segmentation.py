"""
Segmentation helpers — TOC-driven document segmentation.

Segment-building and persistence helpers used by the segmentation_agent subgraph.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent.schemas import (
    SegmentManifest,
    SegmentManifestEntry,
    TOCEntry,
)
from agent.tools.file_tools import list_all_logical_page_nums
from agent.tools.text_tools import count_tokens
from config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Segment building helpers
# ---------------------------------------------------------------------------


def _make_seg_id(index: int) -> str:
    return f"s_{index:03d}"


def _read_pages_with_offsets(
    logical_page_nums: list[int],
) -> tuple[str, list[tuple[int, int, int]]]:
    """
    Read enriched_pages/page_<n>.md for each logical page number in order.
    Returns:
        full_text   — pages joined with "\\n\\n" (same separator as read_logical_pages)
        page_spans  — list of (page_num, char_start, char_end_exclusive) for each
                      page that was successfully read; missing files are skipped.
    """
    pages_dir = Path(settings.enriched_pages_dir)
    parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for n in sorted(logical_page_nums):
        page_file = pages_dir / f"page_{n}.md"
        if not page_file.exists():
            logger.debug("Logical page %d not found in enriched_pages, skipping", n)
            continue
        try:
            text = page_file.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not read %s: %s", page_file, exc)
            continue

        if parts:
            # account for the "\n\n" separator that will be inserted between parts
            cursor += 2

        start = cursor
        end = cursor + len(text)
        page_spans.append((n, start, end))
        parts.append(text)
        cursor = end

    full_text = "\n\n".join(parts)
    return full_text, page_spans


def _chunk_text_with_pages(
    full_text: str,
    page_spans: list[tuple[int, int, int]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, list[int]]]:
    """
    Split full_text into overlapping chunks and map each chunk back to the
    logical page numbers it overlaps.

    Returns a list of (chunk_text, sorted_page_nums) pairs.
    """
    if not full_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    docs = splitter.create_documents([full_text])

    result: list[tuple[str, list[int]]] = []
    for doc in docs:
        s = doc.metadata["start_index"]
        e = s + len(doc.page_content)
        pages = sorted({p for p, ps, pe in page_spans if ps < e and pe > s})
        result.append((doc.page_content, pages))

    return result


def _build_segments_from_toc(
    doc_id: str,
    entries: list[TOCEntry],
) -> list[SegmentManifestEntry]:
    """
    Build chunked SegmentManifestEntry objects per TOCEntry.

    Each TOC section's text is split into ~segment_chunk_size character chunks
    (with segment_chunk_overlap overlap) via RecursiveCharacterTextSplitter.
    Each chunk gets its own SegmentManifestEntry with exact page numbers derived
    from the character offsets of the chunk within the concatenated section text.

    Overlapping or out-of-order TOC entries are sorted and overlaps are clipped so
    each logical page belongs to at most one section.
    """
    sorted_entries = sorted(entries, key=lambda e: e.start_page)
    used_logical: set[int] = set()

    segments: list[SegmentManifestEntry] = []
    next_idx = 0

    for entry in sorted_entries:
        logical_pages = [
            n
            for n in range(entry.start_page, entry.end_page + 1)
            if n not in used_logical
        ]

        if not logical_pages:
            logger.warning(
                "TOC entry '%s' (logical %d–%d) has no available pages — skipping",
                entry.section_name,
                entry.start_page,
                entry.end_page,
            )
            continue

        used_logical.update(logical_pages)
        full_text, page_spans = _read_pages_with_offsets(logical_pages)

        if not full_text.strip():
            logger.warning(
                "TOC entry '%s' (logical %d–%d) produced no text — skipping",
                entry.section_name,
                entry.start_page,
                entry.end_page,
            )
            continue

        chunks = _chunk_text_with_pages(
            full_text,
            page_spans,
            settings.segment_chunk_size,
            settings.segment_chunk_overlap,
        )

        for chunk_text, chunk_pages in chunks:
            seg_id = _make_seg_id(next_idx)
            token_count = count_tokens(chunk_text)
            segments.append(
                SegmentManifestEntry(
                    seg_id=seg_id,
                    section_name=entry.section_name,
                    chapter_name=entry.chapter_name,
                    pages=chunk_pages,
                    token_count=token_count,
                    text=chunk_text,
                )
            )
            logger.debug(
                "Built chunk %s: '%s' pages=%s, %d tokens",
                seg_id,
                entry.section_name,
                chunk_pages,
                token_count,
            )
            next_idx += 1

    return segments


def _build_whole_doc_segments(doc_id: str) -> list[SegmentManifestEntry]:
    """
    Fallback: chunk the entire document when no TOC is found.
    Uses all logical pages (page_<N>.md files) present in enriched_pages/ in order.
    Returns a list of chunked SegmentManifestEntry objects.
    """
    logical_nums = list_all_logical_page_nums()
    full_text, page_spans = _read_pages_with_offsets(logical_nums)

    logger.info(
        "Whole-doc fallback: %d logical pages, chunking with size=%d overlap=%d",
        len(logical_nums),
        settings.segment_chunk_size,
        settings.segment_chunk_overlap,
    )

    chunks = _chunk_text_with_pages(
        full_text,
        page_spans,
        settings.segment_chunk_size,
        settings.segment_chunk_overlap,
    )

    if not chunks:
        # last-resort: return a single empty-ish segment so callers always get a list
        return [
            SegmentManifestEntry(
                seg_id="s_000",
                section_name="Document",
                chapter_name="",
                pages=logical_nums[:1] or [1],
                token_count=0,
                text="",
            )
        ]

    segments: list[SegmentManifestEntry] = []
    for idx, (chunk_text, chunk_pages) in enumerate(chunks):
        seg_id = _make_seg_id(idx)
        token_count = count_tokens(chunk_text)
        segments.append(
            SegmentManifestEntry(
                seg_id=seg_id,
                section_name="Document",
                chapter_name="",
                pages=chunk_pages,
                token_count=token_count,
                text=chunk_text,
            )
        )
        logger.debug(
            "Whole-doc chunk %s: pages=%s, %d tokens", seg_id, chunk_pages, token_count
        )

    return segments


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _to_mongo_shape(seg: SegmentManifestEntry, doc_id: str) -> dict:
    """
    Map a SegmentManifestEntry to the Mongo Segment schema.
    MongoDB auto-generates _id; the returned ObjectId string is stored in agent state.
    """
    return {
        "doc_id": doc_id,
        "seg_id": seg.seg_id,
        "section_name": seg.section_name,
        "chapter_name": seg.chapter_name or None,
        "pages": seg.pages,
        "token_count": seg.token_count,
        "text": seg.text,
    }


def _write_segments_json(doc_id: str, segments: list[SegmentManifestEntry]) -> None:
    """Write the segment manifest to segment_output/segments.json."""
    out_dir = Path(settings.segment_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = SegmentManifest(doc_id=doc_id, segments=segments)
    out_path = out_dir / "segments.json"
    out_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Segments written to %s (%d segments)", out_path, len(segments))

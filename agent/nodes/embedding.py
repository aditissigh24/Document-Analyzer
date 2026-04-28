"""
Embedding node — fetches pre-chunked segments from Mongo and upserts hybrid
(dense Nomic + sparse BM42) embeddings to Qdrant.
"""

from __future__ import annotations

import asyncio
import logging

import db.repositories as repo
from agent.tools.segment_embedding import index_segments
from agent.state import IngestionState
from config import settings

logger = logging.getLogger(__name__)


async def embed_segments_node(state: IngestionState) -> dict:
    """
    1. Fetch all segments for doc_id from Mongo (blocking call wrapped in to_thread).
    2. Embed with dense (Nomic) + sparse (BM42) via FastEmbed (blocking, offloaded to thread).
    3. Upsert to Qdrant with metadata: section_name, chapter_name, pages, token_count.

    Point ids are stable (uuid5 of doc_id + seg_id) so re-runs are idempotent.
    """
    doc_id = state["doc_id"]

    logger.info("[embed] Fetching segments for doc=%s …", doc_id)
    segments = await asyncio.to_thread(
        repo.get_segments,
        doc_id,
        ["seg_id", "text", "section_name", "chapter_name", "pages", "token_count"],
    )

    if not segments:
        logger.warning(
            "[embed] No segments found for doc=%s — skipping embedding", doc_id
        )
        return {"embedded_segment_count": 0}

    logger.info(
        "[embed] %d segments → embedding (dense=%r, sparse=%r) for doc=%s",
        len(segments),
        settings.dense_embedding_model,
        settings.sparse_embedding_model,
        doc_id,
    )

    n = await asyncio.to_thread(index_segments, doc_id, segments)

    logger.info("[embed] %d segments upserted to Qdrant for doc=%s", n, doc_id)
    return {"embedded_segment_count": n}

"""
Hybrid embedding for document segments.

Dense:  nomic-ai/nomic-embed-text-v1 via FastEmbed (768-dim, cosine)
Sparse: Qdrant/bm42-all-minilm-l6-v2-attentions via FastEmbed

No chunking — segments are pre-chunked by the segmentation node.
Upserts use stable uuid5 point ids so re-runs are fully idempotent.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from config import settings

logger = logging.getLogger(__name__)

_qdrant: Optional[QdrantClient] = None
_dense_model = None
_sparse_model = None


# ---------------------------------------------------------------------------
# Lazy-init helpers
# ---------------------------------------------------------------------------


def get_qdrant() -> QdrantClient:
    """Lazy-init Qdrant client and ensure the hybrid collection exists."""
    global _qdrant
    if _qdrant is not None:
        return _qdrant

    _qdrant = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=60,
        check_compatibility=False,
    )

    existing = {c.name for c in _qdrant.get_collections().collections}
    if settings.qdrant_collection not in existing:
        _qdrant.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                "dense": VectorParams(
                    size=settings.dense_embedding_dim,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        for field in (
            "metadata.doc_id",
            "metadata.section_name",
            "metadata.chapter_name",
        ):
            _qdrant.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name=field,
                field_schema="keyword",
            )
        logger.info(
            "[seg_emb] Created Qdrant collection %r", settings.qdrant_collection
        )
    else:
        logger.debug(
            "[seg_emb] Using existing Qdrant collection %r", settings.qdrant_collection
        )

    return _qdrant


def get_dense_model():
    """Lazy-init FastEmbed Nomic dense model."""
    global _dense_model
    if _dense_model is None:
        from fastembed import TextEmbedding

        logger.info(
            "[seg_emb] Loading dense model %r (first call downloads weights) …",
            settings.dense_embedding_model,
        )
        _dense_model = TextEmbedding(model_name=settings.dense_embedding_model)
        logger.info("[seg_emb] Dense model loaded.")
    return _dense_model


def get_sparse_model():
    """Lazy-init FastEmbed BM42 sparse model."""
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        logger.info(
            "[seg_emb] Loading sparse model %r (first call downloads weights) …",
            settings.sparse_embedding_model,
        )
        _sparse_model = SparseTextEmbedding(model_name=settings.sparse_embedding_model)
        logger.info("[seg_emb] Sparse model loaded.")
    return _sparse_model


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def embed_dense(texts: list[str]) -> list[list[float]]:
    """
    Generate dense Nomic embeddings for a list of texts.
    Prepends the indexing task prefix required by nomic-embed-text-v1.
    Logs progress per embed batch so you can see how many segments are done.
    """
    if not texts:
        return []

    model = get_dense_model()
    batch_size = settings.embed_batch_size
    total = len(texts)
    total_batches = (total + batch_size - 1) // batch_size
    results: list[list[float]] = []

    for batch_num, start in enumerate(range(0, total, batch_size), 1):
        batch = texts[start : start + batch_size]
        prefixed = [settings.dense_embedding_doc_prefix + t for t in batch]
        batch_vecs = [
            emb.tolist() for emb in model.embed(prefixed, batch_size=batch_size)
        ]
        results.extend(batch_vecs)
        done = min(start + batch_size, total)
        pct = int(done / total * 100)
        logger.info(
            "[seg_emb][dense] batch %d/%d | segments %d–%d of %d | %d%% done",
            batch_num,
            total_batches,
            start + 1,
            done,
            total,
            pct,
        )

    return results


def embed_sparse(texts: list[str]) -> list[dict]:
    """
    Generate sparse BM42 embeddings for a list of texts.
    Logs progress per embed batch.
    """
    if not texts:
        return []

    model = get_sparse_model()
    batch_size = settings.embed_batch_size
    total = len(texts)
    total_batches = (total + batch_size - 1) // batch_size
    results: list[dict] = []

    for batch_num, start in enumerate(range(0, total, batch_size), 1):
        batch = texts[start : start + batch_size]
        try:
            batch_results = [
                {
                    "indices": emb.indices.tolist(),
                    "values": [float(v) for v in emb.values],
                }
                for emb in model.embed(batch, batch_size=batch_size)
            ]
        except Exception as exc:
            logger.warning(
                "[seg_emb][sparse] batch %d/%d failed: %s — using empty vectors",
                batch_num,
                total_batches,
                exc,
            )
            batch_results = [{"indices": [], "values": []} for _ in batch]
        results.extend(batch_results)
        done = min(start + batch_size, total)
        pct = int(done / total * 100)
        logger.info(
            "[seg_emb][sparse] batch %d/%d | segments %d–%d of %d | %d%% done",
            batch_num,
            total_batches,
            start + 1,
            done,
            total,
            pct,
        )

    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def index_segments(doc_id: str, segments: list[dict]) -> int:
    """
    Embed all segments (dense + sparse) and upsert to Qdrant.

    Point ids are stable uuid5 derived from (doc_id, seg_id), so re-runs
    are fully idempotent — existing points are updated in place.

    Returns the number of points upserted.
    """
    if not segments:
        return 0

    texts = [s.get("text", "") for s in segments]
    total = len(texts)
    embed_batches = (total + settings.embed_batch_size - 1) // settings.embed_batch_size
    upsert_batches = (
        total + settings.qdrant_upsert_batch_size - 1
    ) // settings.qdrant_upsert_batch_size

    logger.info(
        "[seg_emb] ── Starting embedding for doc=%s ──────────────────",
        doc_id,
    )
    logger.info(
        "[seg_emb] %d segments | embed_batch=%d (%d batches) | upsert_batch=%d (%d batches)",
        total,
        settings.embed_batch_size,
        embed_batches,
        settings.qdrant_upsert_batch_size,
        upsert_batches,
    )

    logger.info("[seg_emb] Step 1/3 — Dense encoding …")
    dense_vecs = embed_dense(texts)
    logger.info("[seg_emb] Step 2/3 — Sparse encoding …")
    sparse_vecs = embed_sparse(texts)

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{s.get('seg_id', i)}")),
            vector={
                "dense": d,
                "sparse": SparseVector(
                    indices=sp["indices"],
                    values=sp["values"],
                ),
            },
            payload={
                "page_content": s.get("text", ""),
                "metadata": {
                    "doc_id": doc_id,
                    "seg_id": s.get("seg_id", ""),
                    "section_name": s.get("section_name", ""),
                    "chapter_name": s.get("chapter_name") or "",
                    "pages": s.get("pages", []),
                    "token_count": s.get("token_count", 0),
                },
            },
        )
        for i, (s, d, sp) in enumerate(zip(segments, dense_vecs, sparse_vecs))
    ]

    client = get_qdrant()
    batch_size = settings.qdrant_upsert_batch_size
    max_retries = settings.qdrant_upsert_max_retries
    upserted = 0

    logger.info("[seg_emb] Step 3/3 — Upserting %d points to Qdrant …", len(points))

    for batch_start in range(0, len(points), batch_size):
        batch = points[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = upsert_batches

        for attempt in range(max_retries):
            try:
                client.upsert(collection_name=settings.qdrant_collection, points=batch)
                upserted += len(batch)
                logger.info(
                    "[seg_emb] Upserted batch %d/%d (%d points) to %r",
                    batch_num,
                    total_batches,
                    len(batch),
                    settings.qdrant_collection,
                )
                break
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.error(
                        "[seg_emb] Upsert batch %d/%d FAILED after %d attempts: %s",
                        batch_num,
                        total_batches,
                        max_retries,
                        exc,
                    )
                    raise
                wait = 2**attempt
                logger.warning(
                    "[seg_emb] Upsert batch %d/%d attempt %d failed (%s) — retrying in %ds …",
                    batch_num,
                    total_batches,
                    attempt + 1,
                    exc,
                    wait,
                )
                time.sleep(wait)

    logger.info(
        "[seg_emb] ── Done: %d/%d segments upserted to %r ──────────────",
        upserted,
        total,
        settings.qdrant_collection,
    )
    return upserted

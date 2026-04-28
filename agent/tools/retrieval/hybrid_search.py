"""
Hybrid RAG search tool for the Retrieval Agent.

Uses the same embedding stack as the ingestion pipeline:
  Dense:  nomic-ai/nomic-embed-text-v1 via FastEmbed (768-dim, cosine)
  Sparse: Qdrant/bm42-all-minilm-l6-v2-attentions via FastEmbed (BM42)
  Fusion: Reciprocal Rank Fusion (RRF) — falls back to dense-only on error.

Query embedding applies the "search_query: " task prefix required by
nomic-embed-text-v1 (distinct from the "search_document: " prefix used at
index time).
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
    SparseVector,
)

from config import settings
from agent.tools.segment_embedding import embed_sparse, get_dense_model, get_qdrant

logger = logging.getLogger(__name__)


def _embed_query_dense(text: str) -> list[float]:
    """
    Embed a single query string with the Nomic dense model.
    Applies the query-task prefix ("search_query: ") — different from the
    "search_document: " prefix used during ingestion.
    """
    model = get_dense_model()
    prefixed = settings.dense_embedding_query_prefix + text
    return next(model.embed([prefixed])).tolist()


def _hybrid_search(
    query: str,
    doc_id: str,
    top_k: int = 5,
    dedupe_by_page: bool = True,
) -> list[dict]:
    """
    Hybrid search using dense + sparse with RRF fusion.
    Falls back to dense-only when sparse vectors are unavailable.
    """
    client = get_qdrant()

    flt = Filter(
        must=[FieldCondition(key="metadata.doc_id", match=MatchValue(value=doc_id))]
    )

    dense_q = _embed_query_dense(query)
    sparse_q = embed_sparse([query])[0]

    fetch_n = top_k * 3 if dedupe_by_page else top_k
    points = []

    try:
        if sparse_q.get("indices"):
            response = client.query_points(
                collection_name=settings.qdrant_collection,
                prefetch=[
                    Prefetch(query=dense_q, using="dense", filter=flt, limit=fetch_n),
                    Prefetch(
                        query=SparseVector(
                            indices=sparse_q["indices"], values=sparse_q["values"]
                        ),
                        using="sparse",
                        filter=flt,
                        limit=fetch_n,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=fetch_n,
                with_payload=True,
            )
        else:
            response = client.query_points(
                collection_name=settings.qdrant_collection,
                query=dense_q,
                using="dense",
                query_filter=flt,
                limit=fetch_n,
                with_payload=True,
            )
        points = response.points
    except Exception as exc:
        logger.error("Hybrid search failed, falling back to dense-only: %s", exc)
        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=dense_q,
            using="dense",
            query_filter=flt,
            limit=fetch_n,
            with_payload=True,
        )
        points = response.points

    results: list[dict] = []
    for p in points:
        meta = (p.payload or {}).get("metadata", {})
        score = float(p.score)
        results.append(
            {
                "id": str(p.id),
                "score": score,
                "text": (p.payload or {}).get("page_content", ""),
                "page": meta.get("page", 1),
                "chunk_id": meta.get("chunk_id"),
                "doc_id": meta.get("doc_id"),
                "start_pos": meta.get("start_pos", 0),
                "end_pos": meta.get("end_pos", 0),
                "confidence": (
                    "High" if score > 0.8 else ("Medium" if score > 0.6 else "Low")
                ),
            }
        )

    if dedupe_by_page:
        best: dict[int, dict] = {}
        for r in results:
            page = r["page"]
            if page not in best or r["score"] > best[page]["score"]:
                best[page] = r
        results = sorted(best.values(), key=lambda x: x["score"], reverse=True)

    return results[:top_k]


@tool
def hybrid_rag_search(
    query: str,
    doc_id: str,
    top_k: int = 5,
    section_hint: Optional[str] = None,
    chapter_hint: Optional[str] = None,
) -> list[dict]:
    """
    Search the document's vector index using hybrid RAG (dense + sparse with RRF fusion).

    Use this tool to find specific verbatim passages, quotes, numbers, dates, or named
    items from the original document text. Prefer this over structured-summary tools when
    the answer requires raw text rather than aggregated analysis.

    Args:
        query: Natural language search query — describe what you're looking for.
        doc_id: Document ID to restrict the search to. Always provided programmatically.
        top_k: Maximum number of text chunks to return (default 5, max 10).
               Increase for broad questions; decrease for very specific lookups.
        section_hint: Optional section name to include in the query for better focus.
                      Does not filter results — used to enrich the query text.
        chapter_hint: Optional chapter name to include in the query for better focus.
                      Does not filter results — used to enrich the query text.

    Returns:
        List of dicts, each with:
            - text: the raw chunk text
            - score: relevance score (higher is better)
            - page: page number in the original PDF
            - chunk_id: unique chunk identifier
            - doc_id: document identifier
            - start_pos / end_pos: character offsets within the page
            - confidence: "High" / "Medium" / "Low" based on score threshold

    Example use cases:
        - "Find the exact wording of the carbon neutrality target"
        - "What does the document say about the Board composition?"
        - "Retrieve passages mentioning specific revenue figures"
    """
    enriched_query = query
    if section_hint:
        enriched_query = f"[{section_hint}] {enriched_query}"
    if chapter_hint:
        enriched_query = f"[{chapter_hint}] {enriched_query}"

    top_k = max(1, min(top_k, 10))

    return _hybrid_search(
        query=enriched_query,
        doc_id=doc_id,
        top_k=top_k,
        dedupe_by_page=False,
    )

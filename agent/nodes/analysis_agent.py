"""
Analysis Agent — LangGraph subgraph.

Processes all segments for a document in sequential batches, calling the LLM
with semaphore-throttled parallelism within each batch.

State mapping (subgraph <-> parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id                — document identifier passed in from parent
    run_id                — run identifier passed in from parent
    segment_ids           — list of segment ObjectIds (read from state)
    analyzed_segment_ids  — list of processed segment IDs (written back via operator.add)
  Shared (reducer):
    errors                — accumulated error messages (written back via operator.add)

Topology:
  START -> run_analysis_batched -> END
"""

from __future__ import annotations

import asyncio
import logging
import time

from langgraph.graph import END, START, StateGraph

from agent.nodes.local_analysis import _analyze_one
from agent.state import LocalAnalysisAgentState
from config import settings
import db.repositories as repo

logger = logging.getLogger(__name__)


async def run_analysis_batched_node(state: LocalAnalysisAgentState) -> dict:
    """
    Single node that processes segments in sequential batches.

    Each batch is exactly llm_semaphore segments wide — all run in parallel
    inside the batch, then we wait for all DB writes to finish before
    fetching and starting the next batch. This keeps memory bounded and
    gives clear per-batch progress in the logs.
    """
    doc_id = state["doc_id"]
    run_id = state.get("run_id", "")
    batch_size = settings.llm_semaphore

    logger.info(
        "[analysis_agent] Fetching segment list from Mongo for doc=%s ...", doc_id
    )
    segs = await asyncio.to_thread(
        repo.get_segments, doc_id, ["_id", "seg_id", "section_name"]
    )

    if not segs:
        logger.warning(
            "[analysis_agent] No segments found in Mongo for doc_id=%s — nothing to do",
            doc_id,
        )
        return {"analyzed_segment_ids": []}

    segment_ids = [str(s["_id"]) for s in segs]
    total = len(segment_ids)
    batches = [segment_ids[i : i + batch_size] for i in range(0, total, batch_size)]
    t_start = time.monotonic()
    analyzed_ids: list[str] = []
    errors: list[str] = []

    logger.info(
        "[analysis_agent] Found %d segments -> %d batch(es) of up to %d "
        "(doc=%s, run=%s)",
        total,
        len(batches),
        batch_size,
        doc_id,
        run_id or "—",
    )

    for batch_idx, batch in enumerate(batches, start=1):
        logger.info(
            "[analysis_agent] -- Batch %d/%d  (%d segments) --------------------------",
            batch_idx,
            len(batches),
            len(batch),
        )
        t_batch = time.monotonic()

        results = await asyncio.gather(
            *[_analyze_one(doc_id, sid) for sid in batch],
            return_exceptions=True,
        )

        for sid, result in zip(batch, results):
            if isinstance(result, BaseException):
                msg = f"Segment {sid} raised an exception: {result}"
                logger.error("[analysis_agent] %s", msg)
                errors.append(msg)
            elif result is None:
                errors.append(f"Segment {sid} not found in Mongo")
            else:
                analyzed_ids.append(result)

        done_so_far = len(analyzed_ids)
        elapsed_batch = time.monotonic() - t_batch
        elapsed_total = time.monotonic() - t_start
        pct = done_so_far / total * 100 if total else 0

        logger.info(
            "[analysis_agent] Batch %d/%d done in %.1fs | "
            "progress: %d/%d (%.0f%%) | total elapsed: %.1fs",
            batch_idx,
            len(batches),
            elapsed_batch,
            done_so_far,
            total,
            pct,
            elapsed_total,
        )

    total_elapsed = time.monotonic() - t_start
    avg = total_elapsed / len(analyzed_ids) if analyzed_ids else 0.0

    logger.info("[analysis_agent] ==============================================")
    logger.info(
        "[analysis_agent] DONE  doc=%s  analyzed=%d/%d  errors=%d",
        doc_id,
        len(analyzed_ids),
        total,
        len(errors),
    )
    logger.info(
        "[analysis_agent] Total time: %.1fs  |  Avg per segment: %.1fs",
        total_elapsed,
        avg,
    )
    if errors:
        logger.warning("[analysis_agent] Errors:")
        for err in errors:
            logger.warning("  - %s", err)
    logger.info("[analysis_agent] ==============================================")

    result: dict = {"analyzed_segment_ids": analyzed_ids}
    if errors:
        result["errors"] = errors
    return result


# ---------------------------------------------------------------------------
# Subgraph builder
# ---------------------------------------------------------------------------


def build_analysis_agent_graph():
    """
    Compile the analysis agent subgraph.

    Returns a compiled StateGraph[LocalAnalysisAgentState] ready to be added as a
    node in the parent ingestion graph:

        parent.add_node("analysis_agent", build_analysis_agent_graph())
    """
    builder = StateGraph(LocalAnalysisAgentState)

    builder.add_node("run_analysis_batched", run_analysis_batched_node)
    builder.add_edge(START, "run_analysis_batched")
    builder.add_edge("run_analysis_batched", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

analysis_agent_graph = build_analysis_agent_graph()

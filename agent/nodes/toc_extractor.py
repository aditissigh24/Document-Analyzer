"""
TOC Extractor — agentic window scanner for Table of Contents detection.

Design principle: each window is a FRESH, independent LLM call with its own
system + user messages.  No message history is accumulated across windows, so
the 128K context limit can never be hit by prior tool responses.

Flow:
  for window 0..toc_max_windows-1:
      text = fetch_pages_window(start, end)      # read files directly
      result = LLM.structured_output(TOCExtraction, [system, user+text])
      if result.found:
          return result
  return TOCExtraction(found=False)
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.prompts import TOC_EXTRACTION_SYSTEM, TOC_WINDOW_USER_PROMPT
from agent.schemas import TOCExtraction
from agent.tools.file_tools import fetch_pages_window
from config import settings

logger = logging.getLogger(__name__)


async def extract_toc() -> TOCExtraction:
    """
    Scan enriched_pages in sequential windows to find a Table of Contents.

    Each window is an independent, stateless LLM call — no history accumulates.
    Returns the first successful TOCExtraction or TOCExtraction(found=False)
    if no TOC is found within toc_max_windows windows.
    """
    llm = get_llm("heavy")
    structured_llm = llm.with_structured_output(TOCExtraction)
    sem = get_semaphore()

    window_size = settings.toc_window_size
    max_windows = settings.toc_max_windows

    system_msg = SystemMessage(content=TOC_EXTRACTION_SYSTEM)

    for window_idx in range(max_windows):
        # Physical page numbers for this window (1-based).
        # Start from page 1 — physical_page_1.md and similar cover pages are included.
        # fetch_pages_window checks both page_<N>.md and physical_page_<N>.md.
        start_phys = 1 + window_idx * window_size
        end_phys = start_phys + window_size - 1

        logger.info(
            "TOC scan: window %d/%d — physical pages %d–%d",
            window_idx + 1, max_windows, start_phys, end_phys,
        )

        # Fetch page text off the event loop (file reads are blocking I/O)
        page_text = await asyncio.to_thread(
            fetch_pages_window.invoke,
            {"start_page": start_phys, "end_page": end_phys},
        )

        # Build user message: include the window prompt + actual page content
        user_content = (
            TOC_WINDOW_USER_PROMPT.format(start_page=start_phys, end_page=end_phys)
            + f"\n\n--- Page content ---\n{page_text}"
        )
        user_msg = HumanMessage(content=user_content)

        # Single stateless LLM call for this window
        async with sem:
            try:
                result: TOCExtraction = await llm_invoke(
                    structured_llm, [system_msg, user_msg]
                )
            except Exception as exc:
                logger.warning(
                    "TOC window %d LLM call failed: %s — skipping", window_idx + 1, exc
                )
                continue

        logger.info(
            "TOC window %d result: found=%s, entries=%d, reasoning=%r",
            window_idx + 1,
            result.found,
            len(result.entries),
            result.reasoning[:120],
        )

        if result.found and result.entries:
            logger.info(
                "TOC found in window %d (physical pages %d–%d) with %d entries",
                window_idx + 1, start_phys, end_phys, len(result.entries),
            )
            return result

    logger.warning(
        "TOC not found after scanning %d windows (%d physical pages). "
        "Falling back to whole-document segment.",
        max_windows,
        max_windows * window_size,
    )
    return TOCExtraction(found=False, entries=[], reasoning="No TOC found in scanned windows")

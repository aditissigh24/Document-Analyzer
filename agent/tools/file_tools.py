"""
File-system tools for the segmentation agent.

fetch_pages_window      — LangChain @tool used by the TOC extractor sub-agent.
read_logical_pages      — utility: concatenates page_<n>.md files by logical page number.
list_all_logical_page_nums — utility: returns sorted list of all logical page numbers.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from langchain_core.tools import tool

from agent.tools.text_tools import count_tokens, enforce_token_budget
from config import settings

logger = logging.getLogger(__name__)

# Token budget for a single window returned to the TOC agent.
# Keeps well inside 128K even with a system prompt + prior context.
_WINDOW_TOKEN_BUDGET = 12_000


def _page_candidates(pages_dir: Path, phys_id: int) -> list[Path]:
    """
    Return all candidate file paths for a given physical page id.
    Pages with no logical number are stored as physical_page_<N>.md;
    pages with a logical number are stored as page_<N>.md.
    Both can coexist for the same id, so we include both when present.
    """
    candidates = []
    for name in (f"physical_page_{phys_id}.md", f"page_{phys_id}.md"):
        p = pages_dir / name
        if p.exists():
            candidates.append(p)
    return candidates


@tool
def fetch_pages_window(start_page: int, end_page: int) -> str:
    """Return the concatenated markdown text of physical pages [start_page, end_page]
    from the enriched_pages directory.  Checks both page_<N>.md and
    physical_page_<N>.md naming conventions. Result is capped to a token budget.

    Args:
        start_page: First physical page number to include (inclusive).
        end_page:   Last physical page number to include (inclusive).

    Returns:
        A single string with each page separated by a page-number header.
        Returns a message string if no matching files exist.
    """
    pages_dir = Path(settings.enriched_pages_dir)
    parts: list[str] = []

    for phys_id in range(start_page, end_page + 1):
        for page_file in _page_candidates(pages_dir, phys_id):
            try:
                text = page_file.read_text(encoding="utf-8")
                parts.append(f"=== Physical page {phys_id} ({page_file.name}) ===\n{text}")
            except OSError as exc:
                logger.warning("Could not read %s: %s", page_file, exc)

    if not parts:
        return f"[No enriched page files found for physical pages {start_page}–{end_page}]"

    combined = "\n\n".join(parts)
    budgeted = enforce_token_budget(combined, _WINDOW_TOKEN_BUDGET)

    if count_tokens(budgeted) < count_tokens(combined):
        budgeted += f"\n\n[... content truncated to {_WINDOW_TOKEN_BUDGET} tokens ...]"

    return budgeted


# ---------------------------------------------------------------------------
# Non-tool utilities (used by segmentation.py directly)
# ---------------------------------------------------------------------------

def read_logical_pages(logical_page_nums: list[int]) -> str:
    """
    Read and concatenate enriched_pages/page_<n>.md files by logical page number.
    The ingestion pipeline stores a page with printed number N as page_N.md, so
    the TOC's start_page/end_page values map directly to filenames.
    Missing files are silently skipped and logged.

    Returns the raw concatenated text (no token truncation — callers enforce budgets).
    """
    pages_dir = Path(settings.enriched_pages_dir)
    parts: list[str] = []

    for n in sorted(logical_page_nums):
        page_file = pages_dir / f"page_{n}.md"
        if page_file.exists():
            try:
                parts.append(page_file.read_text(encoding="utf-8"))
            except OSError as exc:
                logger.warning("Could not read %s: %s", page_file, exc)
        else:
            logger.debug("Logical page %d not found in enriched_pages, skipping", n)

    return "\n\n".join(parts)


def list_all_logical_page_nums() -> list[int]:
    """
    Return sorted list of all logical page numbers present in enriched_pages/.
    Only considers page_<N>.md files (pages that had a printed page number).
    Pages without a printed number (physical_page_<N>.md) are excluded because
    they carry no logical page identity.
    """
    pages_dir = Path(settings.enriched_pages_dir)
    nums: list[int] = []
    for fname in os.listdir(pages_dir):
        if fname.startswith("page_") and fname.endswith(".md"):
            try:
                nums.append(int(fname[5:-3]))
            except ValueError:
                pass
    return sorted(nums)

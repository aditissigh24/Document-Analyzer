"""
Ingestion Agent — LangGraph subgraph.

Converts a PDF from Input/ into enriched markdown pages ready for the
segmentation pipeline.  Three sequential nodes:

  marker_ocr       — runs marker-pdf page-by-page; writes pages/ and images/
  preprocess_images — filters out small icons; writes final_images/
  enrich_pages     — replaces image refs with LLM descriptions; writes enriched_pages/
                     then copies any un-enriched pages straight across (backfill)

Topology:
  START → marker_ocr → preprocess_images → enrich_pages → END

State mapping (subgraph ↔ parent):
  Shared keys (auto-mapped by LangGraph):
    doc_id, name, run_id, errors
  Private counters (written back to parent IngestionState via field-name matching):
    page_count, image_count, content_image_count, icon_image_count,
    enriched_pages, images_described, icons_removed, missing_images
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any

import fitz
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from agent.llm import get_llm, get_semaphore, llm_invoke
from agent.prompts import IMAGE_DESCRIPTION_PROMPT
from agent.state import IngestionAgentState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output directories (relative to repo root)
# ---------------------------------------------------------------------------

_OUTPUT_ROOT = Path("ingestion_output")
_PAGES_DIR = _OUTPUT_ROOT / "pages"
_IMAGES_DIR = _OUTPUT_ROOT / "images"
_FINAL_IMAGES = _OUTPUT_ROOT / "final_images"
_ENRICHED_DIR = _OUTPUT_ROOT / "enriched_pages"
_MAP_PATH = _OUTPUT_ROOT / "page_map.json"

# ---------------------------------------------------------------------------
# Marker model singleton — loaded once per process
# ---------------------------------------------------------------------------

_marker_lock: asyncio.Lock | None = None
_artifact_dict: dict | None = None


def _get_marker_lock() -> asyncio.Lock:
    global _marker_lock
    if _marker_lock is None:
        _marker_lock = asyncio.Lock()
    return _marker_lock


def _create_model_dict() -> dict:
    from marker.models import create_model_dict  # type: ignore[import]

    return create_model_dict()


async def _load_marker_models() -> dict:
    """Load marker models lazily; returns the artifact dict (cached)."""
    global _artifact_dict
    lock = _get_marker_lock()
    async with lock:
        if _artifact_dict is None:
            logger.info("Loading marker-pdf models (one-time, ~30-60s)…")
            _artifact_dict = await asyncio.to_thread(_create_model_dict)
            logger.info("marker-pdf models loaded.")
    return _artifact_dict  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# marker_ocr helpers (ported from marker_colab.ipynb Cell 6)
# ---------------------------------------------------------------------------

_RUPEE_RE = re.compile(r"`(?=[\d\*])")
_PAGE_NUM_RE = re.compile(r"^\d{1,3}$")


def _fix_rupee(text: str) -> str:
    return _RUPEE_RE.sub("₹", text)


def _detect_printed_page_number(pdf_path: Path, page_idx: int) -> int | None:
    """
    Scan the bottom 4 % of a page for a standalone 1-3 digit number.
    Returns None if no footer page number is detected.
    """
    doc = fitz.open(str(pdf_path))
    page = doc[page_idx]
    h, w = page.rect.height, page.rect.width
    footer = fitz.Rect(0, h * 0.96, w, h)
    d = page.get_text("dict", clip=footer)
    doc.close()

    for blk in d.get("blocks", []):
        for line in blk.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if _PAGE_NUM_RE.fullmatch(text):
                    n = int(text)
                    if 1 <= n <= 400:
                        return n
    return None


def _save_image(img_data: Any, dest: Path) -> str:
    """
    Save a PIL.Image / bytes / base64 str to *dest*.
    Falls back to PNG if the JPEG encoder is broken.
    Returns the actual filename used (may differ if fallback triggered).
    """
    if hasattr(img_data, "save"):  # PIL.Image
        try:
            img_data.save(dest)
            return dest.name
        except (TypeError, OSError):
            png_dest = dest.with_suffix(".png")
            try:
                img = img_data
                if img.mode in ("RGBA", "LA", "P"):
                    img = img.convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                png_dest.write_bytes(buf.getvalue())
                return png_dest.name
            except Exception as exc:
                logger.warning("Could not save %s as JPEG or PNG: %s", dest.name, exc)
                return dest.name
    elif isinstance(img_data, (bytes, bytearray)):
        dest.write_bytes(img_data)
        return dest.name
    elif isinstance(img_data, str):
        dest.write_bytes(base64.b64decode(img_data))
        return dest.name
    else:
        logger.warning(
            "Unknown image type %s for %s — skipping", type(img_data), dest.name
        )
        return dest.name


def _unpack_rendered(rendered: Any) -> tuple[str, dict]:
    """
    Handle marker-pdf API differences across versions.
    Returns (markdown_text, images_dict).
    """
    from marker.output import text_from_rendered  # type: ignore[import]

    result = text_from_rendered(rendered)

    if isinstance(result, tuple):
        md_text = result[0]
        images: dict = {}
        for item in result[1:]:
            if isinstance(item, dict):
                sample = next(iter(item.values()), None) if item else None
                if sample is not None and not isinstance(
                    sample, (str, int, float, bool)
                ):
                    images = item
                    break
        return md_text, images

    if isinstance(result, str):
        return result, {}

    md_text = getattr(rendered, "markdown", str(result))
    images = getattr(rendered, "images", {})
    return md_text, images


def _process_one_page(
    pdf_path: Path,
    page_idx: int,
    artifact_dict: dict,
) -> tuple[str, dict, int | None]:
    """
    Run marker-pdf on a single page (blocking, called via to_thread).
    Returns (md_text_with_image_refs_rewritten, images_dict, printed_page_or_None).
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TQDM_DISABLE", "1")

    from marker.converters.pdf import PdfConverter  # type: ignore[import]
    from marker.config.parser import ConfigParser  # type: ignore[import]

    cfg = ConfigParser(
        {
            "output_format": "markdown",
            "page_range": str(page_idx),
            "disable_multiprocessing": True,
        }
    ).generate_config_dict()

    conv = PdfConverter(artifact_dict=artifact_dict, config=cfg)

    import contextlib, sys

    with (
        contextlib.redirect_stdout(open(os.devnull, "w")),
        contextlib.redirect_stderr(open(os.devnull, "w")),
    ):
        rendered = conv(str(pdf_path))

    md_text, images = _unpack_rendered(rendered)
    md_text = _fix_rupee(md_text)

    saved_images: dict = {}
    for img_name, img_data in images.items():
        dest = _IMAGES_DIR / img_name
        actual_name = _save_image(img_data, dest)
        md_text = md_text.replace(f"]({img_name})", f"](../images/{actual_name})")
        saved_images[actual_name] = True

    printed = _detect_printed_page_number(pdf_path, page_idx)
    return md_text, saved_images, printed


# ---------------------------------------------------------------------------
# Node 1: marker_ocr_node
# ---------------------------------------------------------------------------


async def marker_ocr_node(state: IngestionAgentState) -> dict:
    """
    Run marker-pdf over every page of the PDF found in Input/<name>.
    Writes pages/ and images/ under ingestion_output/.
    """
    name = state["name"]
    pdf_path = Path("Input") / name

    def _setup() -> int:
        if not pdf_path.exists():
            available = [f.name for f in Path("Input").iterdir() if f.is_file()]
            raise FileNotFoundError(
                f"PDF '{name}' not found in Input/. Available files: {available}"
            )
        for d in (_PAGES_DIR, _IMAGES_DIR):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        _OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(pdf_path))
        n = len(doc)
        doc.close()
        return n

    total_pages = await asyncio.to_thread(_setup)

    logger.info("marker_ocr: %d pages in %s", total_pages, name)

    artifact_dict = await _load_marker_models()

    page_map: dict[int, int | None] = {}
    total_images = 0
    errors: list[str] = []

    for page_idx in range(total_pages):
        physical_page = page_idx + 1
        try:
            md_text, saved_imgs, printed = await asyncio.to_thread(
                _process_one_page, pdf_path, page_idx, artifact_dict
            )
        except Exception as exc:
            msg = f"marker_ocr: page {physical_page} failed: {exc}"
            logger.error(msg)
            errors.append(msg)
            md_text = f"\n\n<!-- PAGE {physical_page} FAILED: {exc} -->\n\n"
            saved_imgs = {}
            printed = None

        page_map[physical_page] = printed
        total_images += len(saved_imgs)

        if printed is not None:
            out_path = _PAGES_DIR / f"page_{printed}.md"
        else:
            out_path = _PAGES_DIR / f"physical_page_{physical_page}.md"

        await asyncio.to_thread(out_path.write_text, md_text, encoding="utf-8")

        # Crash-safe incremental page_map
        await asyncio.to_thread(
            _MAP_PATH.write_text, json.dumps(page_map, indent=2), encoding="utf-8"
        )

        logger.info(
            "marker_ocr: page %d/%d → %s (%d images)",
            physical_page,
            total_pages,
            out_path.name,
            len(saved_imgs),
        )

    logger.info(
        "marker_ocr done: %d pages, %d images total",
        total_pages,
        total_images,
    )

    update: dict = {"page_count": total_pages, "image_count": total_images}
    if errors:
        update["errors"] = errors
    return update


# ---------------------------------------------------------------------------
# preprocess_images helpers (ported from filter_images.py)
# ---------------------------------------------------------------------------

_SIZE_KB_THRESHOLD = 15
_MAX_DIM_THRESHOLD = 500


def _jpeg_dimensions(path: Path) -> tuple[int | None, int | None]:
    """Return (width, height) by parsing JPEG SOF markers — no PIL needed."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return None, None
    i = 2
    while i < len(data) - 4:
        while i < len(data) and data[i] == 0xFF:
            i += 1
        marker = data[i]
        i += 1
        if marker in (0xC0, 0xC1, 0xC2):
            i += 3
            h = struct.unpack(">H", data[i : i + 2])[0]
            i += 2
            w = struct.unpack(">H", data[i : i + 2])[0]
            return w, h
        else:
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            i += seg_len
    return None, None


def _is_icon_or_logo(filename: str, width: int, height: int, size_kb: float) -> bool:
    if "Figure" in filename:
        return False
    return size_kb < _SIZE_KB_THRESHOLD and max(width, height) < _MAX_DIM_THRESHOLD


# ---------------------------------------------------------------------------
# Node 2: preprocess_images_node
# ---------------------------------------------------------------------------


async def preprocess_images_node(state: IngestionAgentState) -> dict:
    """
    Filter images from ingestion_output/images/ — remove small icons/logos,
    copy content images to ingestion_output/final_images/.
    """

    def _run() -> tuple[int, int, int]:
        if _FINAL_IMAGES.exists():
            shutil.rmtree(_FINAL_IMAGES)
        _FINAL_IMAGES.mkdir(parents=True, exist_ok=True)

        all_files = sorted(
            f
            for f in _IMAGES_DIR.iterdir()
            if f.suffix.lower() in (".jpeg", ".jpg", ".png")
        )

        icons: list[dict] = []
        content: list[dict] = []
        skipped: list[str] = []

        for src in all_files:
            size_kb = src.stat().st_size / 1024

            if src.suffix.lower() in (".jpeg", ".jpg"):
                w, h = _jpeg_dimensions(src)
            else:
                # PNG — use fitz for dimensions (already a dep)
                try:
                    doc = fitz.open(str(src))
                    page = doc[0]
                    w, h = int(page.rect.width), int(page.rect.height)
                    doc.close()
                except Exception:
                    w, h = None, None

            if w is None:
                skipped.append(src.name)
                continue

            entry = {"file": src.name, "w": w, "h": h, "size_kb": round(size_kb, 1)}
            if _is_icon_or_logo(src.name, w, h, size_kb):
                icons.append(entry)
            else:
                content.append(entry)
                shutil.copy2(src, _FINAL_IMAGES / src.name)

        summary = {
            "source_dir": str(_IMAGES_DIR),
            "output_dir": str(_FINAL_IMAGES),
            "thresholds": {
                "size_kb": _SIZE_KB_THRESHOLD,
                "max_dim_px": _MAX_DIM_THRESHOLD,
            },
            "counts": {
                "total": len(all_files),
                "icons_filtered": len(icons),
                "content_kept": len(content),
                "skipped": len(skipped),
            },
            "content_images": content,
            "filtered_icons": icons,
        }
        (_FINAL_IMAGES / "_filter_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        logger.info(
            "preprocess_images: total=%d content=%d icons=%d skipped=%d",
            len(all_files),
            len(content),
            len(icons),
            len(skipped),
        )
        return len(content), len(icons), len(skipped)

    content_count, icon_count, _ = await asyncio.to_thread(_run)

    return {
        "content_image_count": content_count,
        "icon_image_count": icon_count,
    }


# ---------------------------------------------------------------------------
# enrich_pages helpers
# ---------------------------------------------------------------------------

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


async def _describe_image(image_path: Path, semaphore: asyncio.Semaphore) -> str:
    """Call gpt-4o vision to describe *image_path*. Rate-limited via semaphore."""

    def _read_b64() -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    b64 = await asyncio.to_thread(_read_b64)

    suffix = image_path.suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else "image/jpeg"

    msg = HumanMessage(
        content=[
            {"type": "text", "text": IMAGE_DESCRIPTION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    )

    llm = get_llm("vision")
    async with semaphore:
        response = await llm_invoke(llm, [msg])

    return (
        response.content if isinstance(response.content, str) else str(response.content)
    ).strip()


async def _enrich_one_page(
    src_path: Path,
    out_path: Path,
    final_imgs: set[str],
    images_dir_files: set[str],
    api_cache: dict[str, str],
    semaphore: asyncio.Semaphore,
) -> dict:
    """
    Process one markdown file.
    Returns stats: {replaced, icons_removed, not_found, written}.
    """
    content = await asyncio.to_thread(src_path.read_text, encoding="utf-8")
    stats = {"replaced": 0, "icons_removed": 0, "not_found": 0, "written": False}

    matches = list(_IMAGE_RE.finditer(content))
    if not matches:
        # No images → copy straight to enriched_pages (handled by backfill)
        return stats

    has_content_image = any(os.path.basename(m.group(2)) in final_imgs for m in matches)
    if not has_content_image:
        return stats

    async def _replace(m: re.Match) -> str:
        alt_text = m.group(1)
        img_fname = os.path.basename(m.group(2))

        if img_fname not in final_imgs:
            if img_fname in images_dir_files:
                stats["icons_removed"] += 1
            else:
                stats["not_found"] += 1
            return ""

        if img_fname not in api_cache:
            try:
                api_cache[img_fname] = await _describe_image(
                    _FINAL_IMAGES / img_fname, semaphore
                )
            except Exception as exc:
                logger.warning("Image description failed for %s: %s", img_fname, exc)
                api_cache[img_fname] = f"[Image description unavailable: {exc}]"

        description = api_cache[img_fname]
        stats["replaced"] += 1
        label = alt_text or img_fname
        return f"\n\n---\n**[Image: {label}]**\n\n{description}\n\n---\n"

    # Apply replacements sequentially within a page (preserves order)
    result = content
    offset = 0
    for m in matches:
        replacement = await _replace(m)
        start = m.start() + offset
        end = m.end() + offset
        result = result[:start] + replacement + result[end:]
        offset += len(replacement) - (m.end() - m.start())

    await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out_path.write_text, result, encoding="utf-8")
    stats["written"] = True
    return stats

    has_content_image = any(os.path.basename(m.group(2)) in final_imgs for m in matches)
    if not has_content_image:
        return stats

    async def _replace(m: re.Match) -> str:
        alt_text = m.group(1)
        img_fname = os.path.basename(m.group(2))
        final_path = _FINAL_IMAGES / img_fname

        if not final_path.exists():
            if (_IMAGES_DIR / img_fname).exists():
                stats["icons_removed"] += 1
            else:
                stats["not_found"] += 1
            return ""

        if img_fname not in api_cache:
            try:
                api_cache[img_fname] = await _describe_image(final_path, semaphore)
            except Exception as exc:
                logger.warning("Image description failed for %s: %s", img_fname, exc)
                api_cache[img_fname] = f"[Image description unavailable: {exc}]"

        description = api_cache[img_fname]
        stats["replaced"] += 1
        label = alt_text or img_fname
        return f"\n\n---\n**[Image: {label}]**\n\n{description}\n\n---\n"

    # Apply replacements sequentially within a page (preserves order)
    result = content
    offset = 0
    for m in matches:
        replacement = await _replace(m)
        start = m.start() + offset
        end = m.end() + offset
        result = result[:start] + replacement + result[end:]
        offset += len(replacement) - (m.end() - m.start())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result, encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# Node 3: enrich_pages_node
# ---------------------------------------------------------------------------


async def enrich_pages_node(state: IngestionAgentState) -> dict:
    """
    Replace markdown image refs with LLM descriptions for content images.
    After processing, backfill any un-enriched pages verbatim so that
    enriched_pages/ is a 1:1 mirror of pages/.
    """

    def _setup():
        if _ENRICHED_DIR.exists():
            shutil.rmtree(_ENRICHED_DIR)
        _ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
        page_files = sorted(_PAGES_DIR.glob("*.md"))
        final_imgs = {
            f.name
            for f in _FINAL_IMAGES.iterdir()
            if f.suffix.lower() in (".jpeg", ".jpg", ".png")
        }
        images_dir_files = {f.name for f in _IMAGES_DIR.iterdir()}
        return page_files, final_imgs, images_dir_files

    page_files, final_imgs, images_dir_files = await asyncio.to_thread(_setup)

    if not page_files:
        logger.warning("enrich_pages: no .md files found in %s", _PAGES_DIR)
        return {
            "enriched_pages": 0,
            "images_described": 0,
            "icons_removed": 0,
            "missing_images": 0,
        }

    api_cache: dict[str, str] = {}
    sem = get_semaphore()

    total_replaced = 0
    total_icons = 0
    total_not_found = 0
    enriched_count = 0
    enriched_names: set[str] = set()
    errors: list[str] = []

    # Process pages concurrently in batches of llm_semaphore size
    from config import settings

    batch_size = settings.llm_semaphore

    for i in range(0, len(page_files), batch_size):
        batch = page_files[i : i + batch_size]
        tasks = [
            _enrich_one_page(
                src,
                _ENRICHED_DIR / src.name,
                final_imgs,
                images_dir_files,
                api_cache,
                sem,
            )
            for src in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for src, result in zip(batch, results):
            if isinstance(result, Exception):
                msg = f"enrich_pages: {src.name} failed: {result}"
                logger.error(msg)
                errors.append(msg)
            else:
                if result["written"]:
                    enriched_count += 1
                    enriched_names.add(src.name)
                total_replaced += result["replaced"]
                total_icons += result["icons_removed"]
                total_not_found += result["not_found"]

    # Backfill: copy any pages/ file not yet in enriched_pages/ verbatim
    def _backfill() -> int:
        backfilled = 0
        for src in page_files:
            if src.name not in enriched_names:
                shutil.copy2(src, _ENRICHED_DIR / src.name)
                backfilled += 1
        return backfilled

    backfilled = await asyncio.to_thread(_backfill)

    logger.info(
        "enrich_pages: enriched=%d backfilled=%d images_described=%d icons_removed=%d missing=%d",
        enriched_count,
        backfilled,
        total_replaced,
        total_icons,
        total_not_found,
    )

    update: dict = {
        "enriched_pages": enriched_count + backfilled,
        "images_described": total_replaced,
        "icons_removed": total_icons,
        "missing_images": total_not_found,
    }
    if errors:
        update["errors"] = errors
    return update


# ---------------------------------------------------------------------------
# Subgraph builder
# ---------------------------------------------------------------------------


def build_ingestion_agent_graph():
    """
    Compile the ingestion agent subgraph.

    Returns a compiled StateGraph[IngestionAgentState] ready to be added
    as a node in the parent ingestion graph:

        parent.add_node("ingestion_agent", build_ingestion_agent_graph())
    """
    builder = StateGraph(IngestionAgentState)

    builder.add_node("marker_ocr", marker_ocr_node)
    builder.add_node("preprocess_images", preprocess_images_node)
    builder.add_node("enrich_pages", enrich_pages_node)

    builder.add_edge(START, "marker_ocr")
    builder.add_edge("marker_ocr", "preprocess_images")
    builder.add_edge("preprocess_images", "enrich_pages")
    builder.add_edge("enrich_pages", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled instance
# ---------------------------------------------------------------------------

ingestion_agent_graph = build_ingestion_agent_graph()

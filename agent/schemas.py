"""
Pydantic schemas used across all agents.
These are the canonical shapes for data flowing in/out of LLM structured-output calls
and for data stored in MongoDB.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Page / OCR
# ---------------------------------------------------------------------------

class PageData(BaseModel):
    page_num: int
    raw_text: str
    ocr_used: bool
    confidence: float = 1.0


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------

class Segment(BaseModel):
    seg_id: str
    doc_id: str
    section_name: str
    chapter_name: str | None = None
    pages: list[int] = Field(..., description="Sorted list of unique logical page numbers contained in this chunk")
    token_count: int
    text: str


# ---------------------------------------------------------------------------
# Local Analysis
# ---------------------------------------------------------------------------

class Entity(BaseModel):
    name: str
    type: Literal["person", "organization", "location", "date", "metric", "other"]
    context: str = ""


class SegmentAnalysis(BaseModel):
    summary: str = Field(..., description="200-300 word dense summary of the section")
    key_entities: list[Entity] = Field(default_factory=list)
    key_claims: list[str] = Field(default_factory=list, description="Important factual assertions")
    decisions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list, description="Internal inconsistencies in this segment")
    topics: list[str] = Field(default_factory=list, description="2-5 topic tags")
    sentiment: Literal["neutral", "positive", "negative", "mixed"] = "neutral"


class SegmentAnalysisRecord(SegmentAnalysis):
    """Full persisted record: LLM analysis fields + segment metadata copied from Mongo."""
    seg_id: str
    section_name: str
    chapter_name: str | None = None
    pages: list[int] = Field(default_factory=list)
    token_count: int = 0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

class SectionSummary(BaseModel):
    section_id: str
    heading: str
    summary: str
    key_claims: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    child_segment_ids: list[str] = Field(default_factory=list)


class ChapterSummary(BaseModel):
    chapter_id: str
    chapter_name: str
    summary: str
    key_claims: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    child_section_ids: list[str] = Field(default_factory=list)
    child_section_names: list[str] = Field(default_factory=list)


class DocumentMasterSummary(BaseModel):
    summary: str = Field(..., description="~2000 word comprehensive document summary")
    top_entities: list[Entity] = Field(default_factory=list)
    top_risks: list[str] = Field(default_factory=list)
    top_decisions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Contradictions
# ---------------------------------------------------------------------------

class Contradiction(BaseModel):
    claim_a: str
    claim_b: str
    section_a: str
    section_b: str
    explanation: str
    severity: Literal["low", "medium", "high"] = "medium"


class ContradictionList(BaseModel):
    contradictions: list[Contradiction] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Query answer
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    segment_id: str | None = None
    section_heading: str | None = None
    page_range: list[int] | None = None


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    query_type: str = ""


# ---------------------------------------------------------------------------
# TOC Extraction
# ---------------------------------------------------------------------------

class TOCEntry(BaseModel):
    chapter_name: str = Field(default="", description="Parent chapter name, empty if top-level section")
    section_name: str = Field(..., description="Name of the section or chapter")
    start_page: int = Field(..., description="Logical (document-printed) start page")
    end_page: int = Field(..., description="Logical (document-printed) end page, inclusive")


class TOCExtraction(BaseModel):
    found: bool = Field(..., description="True only when a real Table of Contents was identified in the scanned pages")
    entries: list[TOCEntry] = Field(default_factory=list, description="Ordered list of TOC entries; empty when found=false")
    reasoning: str = Field(default="", description="Brief explanation of why TOC was found or not found")


# ---------------------------------------------------------------------------
# Segment Manifest (file output shape)
# ---------------------------------------------------------------------------

class SegmentManifestEntry(BaseModel):
    seg_id: str
    section_name: str
    chapter_name: str
    pages: list[int] = Field(..., description="Sorted list of unique logical page numbers contained in this chunk")
    token_count: int
    text: str


class SegmentManifest(BaseModel):
    doc_id: str
    segments: list[SegmentManifestEntry]


# ---------------------------------------------------------------------------
# Aggregation LLM response schemas
# ---------------------------------------------------------------------------

class SectionSummaryResponse(BaseModel):
    summary: str
    key_claims: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list, description="Internal inconsistencies found across segments in this section")


class ChapterSummaryResponse(BaseModel):
    summary: str
    key_claims: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list, description="Cross-section contradictions or inconsistencies in this chapter")


class DocumentSummaryResponse(BaseModel):
    summary: str
    top_entities: list[Entity] = Field(default_factory=list)
    top_risks: list[str] = Field(default_factory=list)
    top_decisions: list[str] = Field(default_factory=list)

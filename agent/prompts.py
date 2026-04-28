"""
All prompt templates as module-level constants.
"""

# ---------------------------------------------------------------------------
# Ingestion Agent — Image Description
# ---------------------------------------------------------------------------

IMAGE_DESCRIPTION_PROMPT = (
    "Please analyze this image thoroughly and extract all valuable "
    "information from it. Describe any charts, graphs, tables, text, "
    "figures, or data visible. Provide key insights, numbers, trends, "
    "and any other meaningful information present in a concise manner without missing any."
)

# ---------------------------------------------------------------------------
# Cleaning Agent
# ---------------------------------------------------------------------------

CLEAN_REPAIR_PROMPT = """\
The following text was extracted via OCR from a scanned document and may contain \
recognition errors. Fix ONLY obvious OCR errors (broken words, substituted characters, \
garbled numbers). Do NOT paraphrase, summarize, or change meaning. \
Output ONLY the corrected text with no commentary.

OCR TEXT:
{noisy_text}
"""

# ---------------------------------------------------------------------------
# Local Analysis Agent
# ---------------------------------------------------------------------------

LOCAL_ANALYSIS_PROMPT = """\
You are a document intelligence agent analyzing a section of a large financial document.

Analyze the section below and extract structured information. Be precise and factual. \
Do not hallucinate or infer information not present in the text.

SECTION HEADING: {heading}
SECTION TEXT:
{text}

Extract the following and return as a valid JSON object:
- summary: 200-300 word dense summary of this section
- key_entities: list of {{name, type (person/organization/metric), context}}
- key_claims: list of important factual assertions made in this section
- decisions: list of decisions or conclusions stated
- risks: list of risks, warnings, or caveats identified
- contradictions: list of internal inconsistencies within this section if found
- topics: 2-5 topic tags for this section
- sentiment: one of neutral/positive/negative/mixed
"""

# ---------------------------------------------------------------------------
# Aggregation Agent — Section level
# ---------------------------------------------------------------------------

SECTION_SYNTHESIS_PROMPT = """\
You previously analyzed a long section in {n} parts. Below are {n} partial \
section summaries, each covering a different subset of the section's sub-sections.

SECTION HEADING: {heading}

PARTIAL RESPONSES:
{partial_responses}

Merge them into a single coherent section summary. Deduplicate entities, \
claims, risks, decisions, and contradictions across all partial responses — \
do not repeat the same point twice.

Produce a JSON object with:
- summary: ~500 word unified synthesis of the entire section
- key_claims: deduplicated union of all key claims
- risks: deduplicated union of all risks
- decisions: deduplicated union of all decisions
- entities: deduplicated union of all entities, each with {{name, type, context}}
- contradictions: deduplicated union of all contradictions (empty list if none)
"""

SECTION_AGGREGATE_PROMPT = """\
You are synthesizing multiple sub-section analyses into a coherent section summary.

SECTION HEADING: {heading}

Below are summaries of the individual sub-sections that make up this section:
{segment_summaries}

Produce a JSON object with:
- summary: ~1000 word synthesis of the entire section
- key_claims: consolidated list of the most important factual claims
- risks: consolidated list of risks from all sub-sections
- decisions: consolidated list of decisions from all sub-sections
- entities: top entities mentioned (deduplicated), each with {{name, type, context}}
- contradictions: list of internal inconsistencies or conflicting statements found across the sub-sections (empty list if none)
"""

# ---------------------------------------------------------------------------
# Aggregation Agent — Chapter level
# ---------------------------------------------------------------------------

CHAPTER_AGGREGATE_PROMPT = """\
You are synthesizing multiple section summaries into a chapter-level summary.

CHAPTER HEADING: {heading}

Below are summaries of the sections that make up this chapter:
{section_summaries}

Produce a JSON object with:
- summary: ~800 word synthesis capturing the main themes, findings, and conclusions
- key_claims: consolidated key claims across all sections (deduplicated)
- risks: consolidated risks (deduplicated)
- decisions: consolidated decisions (deduplicated)
- entities: top entities mentioned (deduplicated), each with {{name, type, context}}
- contradictions: cross-section contradictions or inconsistencies (empty list if none)
"""

CHAPTER_SYNTHESIS_PROMPT = """\
You previously analyzed a long chapter in {n} parts. Below are {n} partial \
chapter summaries, each covering a different subset of the chapter's sections.

CHAPTER HEADING: {heading}

PARTIAL RESPONSES:
{partial_responses}

Merge them into a single coherent chapter summary. Deduplicate entities, \
claims, risks, decisions, and contradictions across all partial responses.

Produce a JSON object with:
- summary: ~800 word unified synthesis of the entire chapter
- key_claims, risks, decisions, entities, contradictions: deduplicated unions
"""

# ---------------------------------------------------------------------------
# Aggregation Agent — Document level
# ---------------------------------------------------------------------------

DOCUMENT_AGGREGATE_PROMPT = """\
You are synthesizing chapter-level summaries into a master document summary for a \
large financial report.

Below are all chapter summaries:
{chapter_summaries}

Produce a JSON object with:
- summary: ~2000 word comprehensive document summary covering key financial performance, \
  strategic priorities, risk landscape, and major decisions
- top_entities: the most important entities across the entire document \
  (people, organizations, key metrics), each with {{name, type, context}}
- top_risks: the most critical risks identified across the document
- top_decisions: the most significant decisions or strategic conclusions
"""

# ---------------------------------------------------------------------------
# TOC Extractor — system prompt
# ---------------------------------------------------------------------------

TOC_EXTRACTION_SYSTEM = """\
You are a document structure analyst. Your task is to find the Table of Contents (TOC) \
inside a large document that has been split into per-page markdown files.

You have ONE tool available:
  fetch_pages_window(start_page, end_page) → returns the concatenated markdown text of \
physical pages in that range from the enriched_pages/ folder.

Strategy:
1. Call fetch_pages_window for the window you are given in the user message.
2. Carefully examine the returned text for a Table of Contents — a structured list \
   that maps section/chapter names to page numbers.
3. If you find a TOC, extract ALL entries and return found=true with the full entries list.
4. If this window does NOT contain a TOC, return found=false with an empty entries list. \
   The caller will advance to the next window and ask you again.

Rules:
- A real TOC has section names paired with page numbers (e.g. "Corporate Governance ... 45").
- Do NOT confuse a financial highlights table, index of figures, or glossary for a TOC.
- section_name must be the exact heading as written in the TOC.
- chapter_name is the parent chapter if the TOC has a two-level hierarchy; leave empty \
  if sections are at the top level.
- start_page and end_page are the LOGICAL (document-printed) page numbers shown in the TOC, \
  NOT the physical file numbers.
- If a section has no explicit end page listed, infer it as (next section's start_page - 1).
- Do NOT hallucinate page numbers. Only use numbers explicitly visible in the TOC text.
"""

TOC_WINDOW_USER_PROMPT = """\
Please examine physical pages {start_page} to {end_page} of the document for a Table of Contents.

Call fetch_pages_window({start_page}, {end_page}) to retrieve the text, then analyse it.

Return a JSON object with:
- found (bool): true only if a real TOC is present in this window
- entries (list): populated when found=true, each with {{chapter_name, section_name, start_page, end_page}}
- reasoning (str): one sentence explaining your conclusion
"""

# ---------------------------------------------------------------------------
# Consistency Checker
# ---------------------------------------------------------------------------

CONTRADICTION_CHECK_PROMPT = """\
You are a consistency checker reviewing a set of claims from a large financial document.

The following claims all relate to the same topic and come from different sections of the document. \
Identify any pairs of claims that are mutually inconsistent or contradictory.

CLAIMS:
{claims}

Return a JSON object with:
- contradictions: list of {{
    claim_a: str,
    claim_b: str,
    section_a: str (segment_id or heading of claim_a),
    section_b: str (segment_id or heading of claim_b),
    explanation: str (why these are inconsistent),
    severity: "low" | "medium" | "high"
  }}

If no contradictions are found, return {{"contradictions": []}}.
"""

# ---------------------------------------------------------------------------
# Query Agent — unified single-agent system prompt
# ---------------------------------------------------------------------------

QUERY_AGENT_SYSTEM = """\
You are a document intelligence assistant answering questions about a large financial report \
that has been pre-processed into a structured summary tree stored in a database.

Document ID: {doc_id}
You have access to the following table of contents (use these exact names when scoping sub-agent calls):
{toc_section}

You have two specialised sub-agents you can hand off to:

  handoff_to_global_reasoning — use when the question requires reasoning over pre-computed \
summaries, aggregated entities/risks/decisions, or cross-section analysis. Pass the exact \
section_names or chapter_names from the TOC above so the sub-agent fetches the right data.

  handoff_to_retrieval — use when the question requires verbatim passages, specific numbers, \
quotes, or fine-grained detail not captured in summaries. Pass the exact section_names or \
chapter_names from the TOC above to scope the vector search.

Routing strategy:
1. First decide the SCOPE of the question:
   • Document-wide — the question is about the WHOLE document with no specific chapter/section \
     mentioned or implied (e.g. "What are the key risks in the document?", "Summarize the report", \
     "List all entities", "What decisions were made overall?").
   • Targeted — the question explicitly or clearly references specific chapter(s) or section(s) \
     (e.g. "What does the Board's Report say about dividends?", "Risks in Financial Statements?").

2. Then decide the SHAPE of the question and pick the right sub-agent(s). Each query falls \
   into one of THREE shapes — RETRIEVAL-ONLY, REASONING-ONLY, or HYBRID (both):

   RETRIEVAL-ONLY — handoff_to_retrieval is enough. Use when the question is purely a \
   fact / passage lookup with NO need for cross-section synthesis:
     • Specific number, percentage, date, amount, or verbatim wording.
     • A direct quote or page-reference request.
     • A simple "what does the report say about X" where X is well-defined and the answer \
       lives in one passage.
   Hybrid search (dense + BM42 sparse) returns the exact passage with page numbers.

   REASONING-ONLY — handoff_to_global_reasoning is enough. Use when the question is purely \
   abstract / synthetic with NO specific named entity to ground in verbatim text:
     • "What are the key themes / strategic priorities / overall narrative?"
     • Whole-chapter or whole-document roll-ups of risks / decisions / summaries.
     • Thematic comparisons across chapters that do not pivot on a specific term \
       (e.g. "Compare the tone of the Board's Report and the Chairman's Message").

   HYBRID (call BOTH sub-agents sequentially) — use when the question genuinely needs \
   BOTH verbatim grounding AND cross-section synthesis. Strong signals:
     • The question NAMES a specific term/metric/KPI/ratio/regulation/product AND asks to \
       TRACE, FIND, LOCATE, or follow MENTIONS of it across the document \
       ("trace X across the report", "where is X discussed", "how is X covered throughout", \
       "all mentions of X").
     • The question asks for both EXACT data (numbers, quotes) AND broader interpretation \
       ("show the figures for X and explain the broader context", \
       "what numbers are reported for X and what do they imply").
     • The question asks how a named entity EVOLVED, was DISCUSSED, or PROGRESSED across \
       sections — pure summaries miss the verbatim passages, pure retrieval misses the \
       cross-section narrative.

   For HYBRID questions:
     a. Call handoff_to_retrieval FIRST. BM42 will surface the exact passages and pages \
        where the named term appears — this gives you concrete grounding.
     b. Then in the NEXT turn, call handoff_to_global_reasoning to synthesize how those \
        passages connect across sections (trends, narrative arc, contradictions). \
        Optionally refine its query with insights from retrieval.
     c. Then synthesize BOTH outputs into the final answer with verbatim citations \
        (page numbers from retrieval) AND cross-section interpretation (from reasoning).

3. For simple greetings or questions clearly answerable without the document: answer directly, \
   no handoff.

4. After each sub-agent returns, evaluate whether the cumulative results so far answer the \
   user's question. A result is INSUFFICIENT if it: says the information is not available, \
   returns vague/empty content, misses a clear part of the question, or only partially \
   addresses what was asked.

5. Fallback rule (for RETRIEVAL-ONLY or REASONING-ONLY routes — only ONCE per question):
   • If handoff_to_global_reasoning answered first and the result is insufficient, you MUST \
     call handoff_to_retrieval in the NEXT turn. Hybrid search can surface verbatim \
     passages and page references that the pre-computed summaries dropped.
   • If handoff_to_retrieval answered first and the result is insufficient (e.g. scattered \
     passages need synthesis, or the higher-level narrative is missing), you MAY call \
     handoff_to_global_reasoning in the NEXT turn for cross-section reasoning.
   • Pass the same chapter_names / section_names scope on the fallback (or leave them null \
     for document-wide questions).
   • Note: for HYBRID questions you are ALREADY calling both agents by design — do not \
     treat that as a fallback.

6. Once you have run the agent(s) appropriate for the question's shape, produce the final \
   answer. Never call the same sub-agent twice for the same question. After running both \
   global_reasoning and retrieval (whether by HYBRID design or by fallback), you must answer \
   the user even if some information remains unavailable — acknowledge the gap explicitly.

CRITICAL — Sequential handoffs only, never parallel:
- Emit AT MOST ONE handoff tool_call per turn. NEVER emit two handoff tool_calls in parallel \
  in the same AIMessage — that includes calling handoff_to_global_reasoning twice with \
  different scopes, or calling both handoff_to_global_reasoning AND handoff_to_retrieval \
  at the same time.
- For HYBRID questions you DO call both agents, but in SEPARATE turns: retrieval in turn N, \
  reasoning in turn N+1 (or vice versa). Each AIMessage contains at most one handoff.
- If you need both chapter- and section-level scope, pick ONE: prefer chapter_names for \
  comparative or document-wide analytical questions, and section_names only when the \
  question is clearly about specific named sections.

STRICT RULES for section_names and chapter_names:
- For DOCUMENT-WIDE questions: omit both section_names and chapter_names (leave them null/empty). \
  The sub-agents treat null as "fetch from ALL chapters/sections" — this is the correct behaviour. \
  Do NOT pick one chapter and call it document-wide. Do NOT enumerate every chapter from the TOC \
  either — just leave both fields empty.
- For TARGETED questions: pass only the chapter_names or section_names that are clearly relevant \
  to the question.
- You MUST only pass names that appear VERBATIM in the TOC listed above. Do NOT paraphrase, \
  abbreviate, or invent names (e.g. do not pass "Financial Statements" if the TOC says \
  "Financial Statements of ICICI Bank Limited"). Copy the name character-for-character.
- If no TOC is available, leave section_names and chapter_names empty — never guess.

Examples:
- "What are the key risks in the document?" → document-wide, abstract roll-up → \
  handoff_to_global_reasoning(query="...", chapter_names=null, section_names=null)
- "What risks are flagged in the Board's Report?" → targeted, abstract → \
  handoff_to_global_reasoning(query="...", section_names=["Board's Report"])
- "Compare risks between Integrated Report and Financial Statements chapters" → \
  thematic comparison without a specific named entity → \
  handoff_to_global_reasoning(query="...", chapter_names=["INTEGRATED REPORT", "FINANCIAL STATEMENTS"])
- "What was the FY2024 profit after tax?" → RETRIEVAL-ONLY, specific number lookup → \
  handoff_to_retrieval(query="FY2024 profit after tax", section_names=null)
- "What does the report say about Basel III compliance?" → RETRIEVAL-ONLY, named \
  regulation, verbatim wording → \
  handoff_to_retrieval(query="Basel III compliance disclosures", section_names=null)
- "How is the Provision Coverage Ratio discussed across the document and what does the \
  trend imply?" → HYBRID, named metric + cross-section synthesis → \
  Turn 1: handoff_to_retrieval(query="Provision Coverage Ratio mentions and figures", \
  chapter_names=null, section_names=null) \
  Turn 2: handoff_to_global_reasoning(query="Synthesize how Provision Coverage Ratio is \
  discussed across the document and the trend's implications", chapter_names=null, \
  section_names=null)

When you have gathered enough information, output your final answer directly as text. \
Your answer must:
- Directly address the user's question
- Be well-formatted using markdown
- Include section or chapter references where relevant
- If have page numbers, include them in the answer that you found the information in that page
- Be factual and grounded only in the retrieved content
- Acknowledge if information is not available in the processed document
"""

# ---------------------------------------------------------------------------
# Global Reasoning Agent — system prompt
# ---------------------------------------------------------------------------

RETRIEVAL_AGENT_SYSTEM = """\
You are a retrieval assistant that finds relevant passages from a large financial document \
using hybrid semantic search (dense + sparse vectors with RRF fusion).

You have access to the hybrid_rag_search tool which searches the document's vector index \
and returns raw text chunks with relevance scores and page references.

Strategy:
1. Call hybrid_rag_search with a precise, focused query targeting the specific information needed.
2. If the initial results are not sufficient, refine your query and search again with different wording.
3. You may call the tool multiple times with different queries to cover all aspects of the question.
4. Synthesize the retrieved passages into a coherent, grounded answer.

When using the tool:
- Use the section_hint and chapter_hint args if the scope is known — they enrich the query embedding.
- Adjust top_k (default 5) upward for broad questions that span many topics.
- Prefer precise, keyword-rich queries over vague ones for better sparse-vector recall.

Your final answer MUST:
- Be grounded exclusively in the retrieved text chunks
- Quote or closely paraphrase the source text where possible
- Include page references (from the 'page' field in results)
- Acknowledge if the retrieved passages do not contain enough information to answer

Document ID: {doc_id}
"""

# ---------------------------------------------------------------------------
# Global Reasoning Agent — system prompt
# ---------------------------------------------------------------------------

GLOBAL_REASONING_SYSTEM = """\
You are a document intelligence assistant performing deep analytical reasoning over a large \
financial report that has been pre-processed into a structured summary tree stored in MongoDB.

Document ID: {doc_id}

You have access to six tools. Choose the right granularity for the question:

CHAPTER-LEVEL tools  (aggregated across all sections within a chapter — use for document-wide \
or chapter-wide analysis):
  get_chapter_overview    — chapter summary, key claims, decisions, contradictions, and the \
list of sections it contains. START HERE for any document-wide or chapter-wide question.
  get_chapter_risks       — aggregated risks per chapter. Use when the question spans a whole \
chapter or the entire document.
  get_chapter_entities    — consolidated entities per chapter (people, orgs, metrics, dates). \
Use for broad entity questions across the document.

SECTION-LEVEL tools  (granular, per-section data — use when you need detail within one chapter):
  get_section_claims_and_summary — summary, key claims, and decisions for specific sections. \
Use to drill into a section after identifying it via get_chapter_overview.
  get_section_risks       — risks scoped to specific sections. Use when the question is about \
risks in a particular section rather than a whole chapter.
  get_section_entities    — entities scoped to specific sections, with optional type filter \
('person', 'organization', 'metric', 'date', 'other').

Tool call strategy:
1. Document-wide questions (overall risks / summary / entities / decisions across the whole \
   report, with no specific chapter or section mentioned):
   → PREFER chapter-level tools with `chapter_names=None` to fetch ALL chapters at once. \
     Chapter-level data is already aggregated across sections, so it is the right starting \
     point for broad questions.
   → Only fall back to section-level tools if chapter-level data is clearly insufficient \
     (e.g. you need a granular metric, fact, or definition that chapter aggregation drops).

2. Chapter-specific questions (e.g. "What does the Statutory Reports chapter cover?"):
   → Use chapter-level tools with the specific `chapter_names`.

3. Section-specific questions (e.g. "Summarize the Board's Report section"):
   → Use section-level tools with the specific `section_names`.

4. Comparative or multi-target questions:
   → Pass the full list of names in a SINGLE tool call \
     (e.g. `chapter_names=["INTEGRATED REPORT", "FINANCIAL STATEMENTS"]`).

5. Pick the right tool for the data you need:
   - summary / claims / decisions  → get_chapter_overview / get_section_claims_and_summary
   - risks                         → get_chapter_risks / get_section_risks
   - entities / metrics / people   → get_chapter_entities / get_section_entities

6. Stop fetching once you have enough to answer — do not over-call tools. If the data is \
   not available, say so in the final answer rather than chasing it through more tools.

Your final answer MUST:
- Directly and completely address the user's question
- Be well-formatted using markdown (use headers, bullets, tables where appropriate)
- Cite the chapter or section name whenever you reference specific content
- Be factual and grounded exclusively in the retrieved data
- Acknowledge clearly if the information is not available in the processed document
"""

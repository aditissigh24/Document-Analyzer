# Multi-Agent Long Document Intelligence

A production-grade document intelligence system built on **LangGraph**, **MongoDB**, and **OpenAI-compatible LLMs** — designed to deliver high-quality answers over large, scanned PDF reports.

---

## Overview

Most RAG systems break down on long documents: context windows overflow, structure is ignored, and reasoning across sections becomes unreliable. This project solves that with a two-pipeline architecture:

- **Ingestion Pipeline** — converts a raw PDF into richly structured, query-ready artifacts using OCR, multimodal enrichment, and hierarchical summarization. All artifacts are persisted to MongoDB.
- **Query Pipeline** — routes each question to either deep global reasoning or hybrid vector retrieval, looping until a confident answer is produced.

Both pipelines are built as LangGraph graphs with isolated, reusable subgraphs, making execution fully inspectable in LangGraph Studio.

---

## Architecture

### Query Pipeline

![Query Pipeline Graph](docs/images/query-pipeline-graph.png)

```
query_agent → route → ┬─ global_reasoning ─┬→ query_agent → … → END
                       └─ retrieval        ─┘
```

| Stage              | What it does                                                                                                                  |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| `query_agent`      | Injects TOC context from Mongo, selects a handoff tool (`global_reasoning` or `retrieval`), writes the final answer when done |
| `global_reasoning` | ReAct subgraph that reasons over section/chapter summaries for synthesis questions                                            |
| `retrieval`        | ReAct subgraph that performs hybrid retrieval for text-grounded answers                                                       |

### Ingestion Pipeline

![Ingestion Pipeline Graph](docs/images/ingestion-pipeline-graph.png)

```
ingestion_agent → segmentation_agent → ┬─ analysis_agent  ─┬→ aggregation_agent → END
                                        └─ embed_segments  ─┘
```

| Stage                | What it does                                                                                                                 |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `ingestion_agent`    | Runs marker-pdf OCR page-wise, filters images, enriches pages with LLM-generated image descriptions                          |
| `segmentation_agent` | ReAct loop that extracts a Table of Contents and segments the document; falls back to whole-document mode if no TOC is found |
| `analysis_agent`     | Batched, semaphore-throttled analysis of each segment; persists results and error telemetry to Mongo                         |
| `embed_segments`     | Embeds segment content for retrieval; runs in parallel with analysis                                                         |
| `aggregation_agent`  | Map-reduce across segments → section summaries → chapter summaries, stored in Mongo for query-time use                       |

The loop continues until the LLM emits a response with no pending tool calls.

---

## Key Design Decisions

**Subgraph architecture** — each concern (OCR, segmentation, analysis, reasoning, retrieval) lives in its own subgraph. Parent graphs only orchestrate; subgraphs own their state.

**Parallelism where it matters** — after segmentation, `analysis_agent` and `embed_segments` run in parallel, cutting end-to-end ingestion time.

**Bounded context** — message-trimming logic keeps tool-call history valid and compact across loops, preventing OpenAI 400 errors on mismatched tool/response pairs.

**Artifact-first persistence** — all structured artifacts (segments, summaries, embeddings) live in MongoDB, keeping LangGraph checkpoint state small and resumable.

**TOC-aware segmentation** — structural fidelity is preserved from the source document, improving cross-section reasoning downstream.

---

## Prerequisites

- Python 3.11+
- MongoDB (local or Atlas)
- OpenAI-compatible API key
- Tesseract OCR in PATH

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd task-01
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `requirements.txt` uses environment markers to handle platform differences — macOS-only packages (`mlx*`, `ocrmac`, `pyobjc*`) are excluded automatically on Windows, and `uvloop` is skipped on win32.

### 4. Configure environment variables

```bash
cp .env.example .env   # macOS/Linux
# Copy-Item .env.example .env  (PowerShell)
```

Set the following in `.env`:

```env
OPENAI_API_KEY=sk-...
MONGO_URI=mongodb://localhost:27017
MONGO_DB_NAME=document_intelligence
```

### 5. Start LangGraph Studio

```bash
langgraph dev
```

Two graphs are registered in `langgraph.json`:

| Name                 | Entrypoint                       |
| -------------------- | -------------------------------- |
| `ingestion_pipeline` | `agent/graph.py:ingestion_graph` |
| `query_pipeline`     | `agent/graph.py:query_graph`     |

---

## CLI Usage

```bash
# Ingest a PDF
python -m main ingest "ICICI Bank Report.pdf"

# Query a document
python -m main query <doc_id> "Compare the risk discussion with the financial disclosures"

# Check ingestion status
python -m main status <doc_id>

# Reset a document (dev only)
python -m main reset <doc_id> --yes
```

See `queries.md` for ready-to-run prompt examples covering summarization, cross-section comparison, structured extraction, contradiction detection, and multi-hop reasoning.

---

## Project Structure

```
task-01/
├── agent/
│   ├── graph.py                    # ingestion_graph, query_graph entrypoints
│   └── nodes/
│       ├── ingestion_agent.py
│       ├── segmentation_agent.py
│       ├── analysis_agent.py
│       ├── embedding.py
│       ├── aggregation_agent.py
│       ├── global_reasoning_agent.py
│       └── retrieval_agent.py
├── main.py                         # CLI entrypoint
├── queries.md                      # Sample query prompts
├── requirements.txt
├── langgraph.json
└── .env.example
```

---

## License

MIT

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # OpenAI
    openai_api_key: str
    openai_base_url: str | None = None

    # Vision model (separate key/base_url so it can point to a different provider)
    vision_model: str = "gpt-4o"
    vision_api_key: str | None = None
    vision_base_url: str | None = None

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "document_intelligence"

    # Models
    heavy_model: str = "gpt-4o"
    light_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # LLM concurrency
    llm_semaphore: int = 8

    # LLM retry / backoff (applied on 429 rate-limit and transient errors)
    llm_max_retries: int = 6  # max attempts before giving up
    llm_retry_base_delay: float = 1.0  # initial wait in seconds
    llm_retry_max_delay: float = 60.0  # cap on exponential backoff
    llm_retry_exp_base: float = 2.0  # multiplier per attempt (delay * exp_base^attempt)

    # Token budgets
    max_context_tokens: int = 120_000
    max_segment_tokens: int = 8_000
    max_section_aggregate_tokens: int = 20_000
    # Max prompt tokens per LLM call when bin-packing segment-analysis blocks for
    # section aggregation. Sections whose blocks exceed this are split into groups,
    # each processed in parallel, then synthesized into one final response.
    section_aggregate_group_token_budget: int = 80_000
    # Max number of sections processed in parallel during section aggregation.
    section_aggregate_concurrency: int = 3
    # Chapter aggregation: same bin-packing semantics as sections, applied to section blocks.
    chapter_aggregate_group_token_budget: int = 80_000
    chapter_aggregate_concurrency: int = 3
    max_chapter_aggregate_tokens: int = 30_000
    max_document_aggregate_tokens: int = 40_000
    max_query_context_tokens: int = 20_000
    max_clean_repair_tokens: int = 2_000

    # OCR thresholds
    ocr_dpi: int = 300
    ocr_min_alpha_ratio: float = 0.4
    ocr_min_char_count: int = 50

    # Ingestion output paths (relative to repo root)
    enriched_pages_dir: str = "ingestion_output/enriched_pages"
    page_map_path: str = "ingestion_output/page_map.json"

    # Segment output
    segment_output_dir: str = "segment_output"
    write_segments_json: bool = (
        True  # toggle: also dump segments to segment_output/segments.json
    )
    segment_chunk_size: int = (
        5000  # characters per chunk (RecursiveCharacterTextSplitter)
    )
    segment_chunk_overlap: int = 600  # character overlap between consecutive chunks

    # TOC extraction
    toc_window_size: int = 5  # physical pages per scanning window
    toc_max_windows: int = 6  # scan at most this many windows (5*6=30 pages)

    # Embedding / Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "segment_embeddings"

    dense_embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    dense_embedding_dim: int = 768
    # Task prefixes required by Nomic embed-text-v1 (applied at embed time)
    dense_embedding_doc_prefix: str = "search_document: "  # used when indexing
    dense_embedding_query_prefix: str = "search_query: "  # used when querying

    sparse_embedding_model: str = "Qdrant/bm42-all-minilm-l6-v2-attentions"

    embed_batch_size: int = 32
    qdrant_upsert_batch_size: int = 100
    qdrant_upsert_max_retries: int = 3


settings = Settings()

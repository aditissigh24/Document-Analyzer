"""
LLM factory — single place to change models.
Swap to a vLLM-backed open-source model by changing this file only.

Retry policy:
  llm_invoke(chain, input) wraps any ainvoke call with exponential backoff.
  429 (rate-limit) and transient 5xx errors are retried automatically.
  All retry knobs live in config: llm_max_retries, llm_retry_base_delay,
  llm_retry_max_delay, llm_retry_exp_base.
"""

import asyncio
import logging
import random
from functools import lru_cache
from typing import Any, Literal

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import RateLimitError, APIStatusError

from config import settings

logger = logging.getLogger(__name__)

# Global semaphore to cap concurrent LLM calls
_semaphore: asyncio.Semaphore | None = None


def get_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(settings.llm_semaphore)
    return _semaphore


@lru_cache(maxsize=8)
def get_llm(
    tier: Literal["heavy", "light", "vision"] = "heavy", temperature: float = 0.0
) -> ChatOpenAI:
    if tier == "vision":
        model = settings.vision_model
        api_key = settings.vision_api_key or settings.openai_api_key
        base_url = settings.vision_base_url or settings.openai_base_url
    else:
        model = settings.heavy_model if tier == "heavy" else settings.light_model
        api_key = settings.openai_api_key
        base_url = settings.openai_base_url
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )


def _is_retryable(exc: BaseException) -> bool:
    """Return True for 429 rate-limit errors and transient 5xx server errors."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    return False


async def llm_invoke(chain: Any, input: Any) -> Any:
    """
    Awaitable wrapper around chain.ainvoke(input) with exponential backoff + jitter.

    Retries on 429 (RateLimitError) and transient 5xx errors up to
    settings.llm_max_retries times. All other exceptions propagate immediately.

    Usage (drop-in replacement for `await chain.ainvoke(input)`):
        result = await llm_invoke(structured_llm, prompt)
    """
    max_retries = settings.llm_max_retries
    base_delay = settings.llm_retry_base_delay
    max_delay = settings.llm_retry_max_delay
    exp_base = settings.llm_retry_exp_base

    for attempt in range(max_retries):
        try:
            return await chain.ainvoke(input)
        except BaseException as exc:
            if not _is_retryable(exc):
                raise

            if attempt == max_retries - 1:
                logger.error(
                    "[llm_invoke] Giving up after %d attempts. Last error: %s",
                    max_retries,
                    exc,
                )
                raise

            # Exponential backoff with ±10% jitter
            delay = min(base_delay * (exp_base**attempt), max_delay)
            delay *= 1.0 + random.uniform(-0.1, 0.1)

            status = getattr(exc, "status_code", "429")
            logger.warning(
                "[llm_invoke] HTTP %s — rate limited. Attempt %d/%d. "
                "Retrying in %.1fs…",
                status,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)

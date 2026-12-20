from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import time
from dataclasses import dataclass

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

logger = logging.getLogger("fde_ops_copilot.embeddings")

TRANSIENT_ERRORS = (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError,
)


class EmbeddingUpstreamError(RuntimeError):
    """Raised when the local or remote embedding provider fails."""

    def __init__(self, detail: str, status_code: int = 502) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


@dataclass
class EmbeddingMetrics:
    total_requests: int = 0
    total_texts_embedded: int = 0
    total_retries: int = 0
    total_failures: int = 0
    total_latency_ms: float = 0.0
    last_dimensions: int = 0

    def snapshot(self) -> dict[str, float | int]:
        avg_ms = (
            round(self.total_latency_ms / self.total_requests, 2)
            if self.total_requests
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "total_texts_embedded": self.total_texts_embedded,
            "total_retries": self.total_retries,
            "total_failures": self.total_failures,
            "avg_latency_ms": avg_ms,
            "dimensions": self.last_dimensions,
        }


class LocalEmbeddingClient:
    """Resilient batched embedding client targeting Ollama's /v1/embeddings."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        batch_size: int | None = None,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "ollama")
        self.model = model or os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
        self.timeout = timeout or float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60.0"))
        self.batch_size = batch_size or int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
        self.max_retries = max_retries

        # max_retries=0 on SDK so we control backoff + metrics identically to llm_client.py
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            max_retries=0,
        )
        self.metrics = EmbeddingMetrics()

    @property
    def _uses_nomic_prefixes(self) -> bool:
        return self.model.lower().startswith("nomic-embed")

    def _apply_prefix(self, texts: list[str], task_prefix: str | None) -> list[str]:
        if not task_prefix or not self._uses_nomic_prefixes:
            return texts
        return [f"{task_prefix}{t}" for t in texts]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                response = await self._client.embeddings.create(
                    model=self.model,
                    input=batch,
                    timeout=self.timeout,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]

                self.metrics.total_requests += 1
                self.metrics.total_texts_embedded += len(vectors)
                self.metrics.total_latency_ms += elapsed_ms
                if vectors:
                    self.metrics.last_dimensions = len(vectors[0])

                return vectors

            except NotFoundError as exc:
                self.metrics.total_failures += 1
                raise EmbeddingUpstreamError(
                    detail=(
                        f"Embedding model '{self.model}' not found in Ollama. "
                        f"Run: ollama pull {self.model}"
                    ),
                    status_code=503,
                ) from exc

            except TRANSIENT_ERRORS as exc:
                if attempt >= self.max_retries:
                    self.metrics.total_failures += 1
                    raise EmbeddingUpstreamError(
                        detail=f"Embedding failed after {attempt + 1} attempts: {exc}",
                        status_code=504 if isinstance(exc, APITimeoutError) else 502,
                    ) from exc

                attempt += 1
                self.metrics.total_retries += 1
                backoff = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
                logger.warning(
                    "Embedding batch transient error (%s). Retrying %d/%d in %.2fs",
                    type(exc).__name__,
                    attempt,
                    self.max_retries,
                    backoff,
                )
                await asyncio.sleep(backoff)

            except Exception as exc:
                self.metrics.total_failures += 1
                raise EmbeddingUpstreamError(
                    detail=f"Unexpected embedding error: {exc}",
                    status_code=502,
                ) from exc

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in CPU-safe batches."""
        if not texts:
            return []

        prefixed = self._apply_prefix(texts, "search_document: ")
        all_vectors: list[list[float]] = []

        for i in range(0, len(prefixed), self.batch_size):
            batch = prefixed[i : i + self.batch_size]
            batch_vectors = await self._embed_batch(batch)
            all_vectors.extend(batch_vectors)

        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single retrieval query."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty.")

        prefixed = self._apply_prefix([cleaned], "search_query: ")
        vectors = await self._embed_batch(prefixed)
        return vectors[0]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Pure-Python cosine similarity for pre-Qdrant testing and local evals."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and have identical dimensions.")

    dot = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
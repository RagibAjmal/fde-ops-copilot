from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable

from flashrank import Ranker, RerankRequest
from pydantic import BaseModel

from vector_store import VectorSearchHit

logger = logging.getLogger("fde_ops_copilot.reranker")

# Matches rag.py's LLMGenerateFn: (messages, max_tokens, timeout) -> (text, model_used)
LLMGenerateFn = Callable[
    [list[dict[str, str]], int, float],
    Awaitable[tuple[str, str]],
]

REWRITE_SYSTEM_PROMPT = """You are a search query optimizer for an engineering operations copilot.

Rewrite the user's latest question into ONE concise, standalone search query optimized for hybrid (keyword + semantic) retrieval.

Rules:
1. Preserve exact error codes, IDs, filenames, service names, and numbers (e.g., DEP-411, CONN_REFUSED, redis-cache-eu).
2. If prior conversation turns are given, resolve pronouns ("he", "it", "that deployment") into explicit names.
3. Strip conversational filler ("hey", "can you tell me", "please check").
4. Output ONLY the rewritten query text—no quotes, no explanations, no bullet points. Maximum 25 words."""


class RerankedHit(BaseModel):
    after_rank: int
    before_rank: int
    rank_delta: int  # positive means promoted upward by cross-encoder
    rerank_score: float
    retrieval_score: float
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str


class FlashRankReranker:
    """
    Production CPU-friendly cross-encoder reranker powered by FlashRank (ONNX).
    Swaps cleanly to Cohere Rerank or Azure Semantic Ranker in cloud prod.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        max_length: int | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("RERANK_MODEL", "ms-marco-MiniLM-L-12-v2")
        self.cache_dir = cache_dir or os.getenv("RERANK_CACHE_DIR", "./model_cache")
        self.max_length = max_length or int(os.getenv("RERANK_MAX_LENGTH", "512"))
        self._ranker: Ranker | None = None

    def init(self) -> None:
        """Load the ONNX cross-encoder once at FastAPI startup."""
        if self._ranker is not None:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        self._ranker = Ranker(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
            max_length=self.max_length,
        )
        logger.info(
            "FlashRank reranker loaded: model='%s' (cache='%s')",
            self.model_name,
            self.cache_dir,
        )

    @property
    def ranker(self) -> Ranker:
        if self._ranker is None:
            self.init()
        assert self._ranker is not None
        return self._ranker

    def _rerank_sync(
        self,
        query: str,
        hits: list[VectorSearchHit],
        top_k: int,
    ) -> list[RerankedHit]:
        if not hits:
            return []

        hit_by_id = {h.chunk_id: h for h in hits}
        passages = [
            {
                "id": h.chunk_id,
                "text": h.text,
                "meta": {"before_rank": h.rank, "retrieval_score": h.score},
            }
            for h in hits
        ]

        results = self.ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked: list[RerankedHit] = []
        for after_rank, item in enumerate(results[:top_k], start=1):
            chunk_id = str(item["id"])
            orig = hit_by_id[chunk_id]
            before_rank = orig.rank
            reranked.append(
                RerankedHit(
                    after_rank=after_rank,
                    before_rank=before_rank,
                    rank_delta=before_rank - after_rank,
                    rerank_score=round(float(item["score"]), 4),
                    retrieval_score=orig.score,
                    chunk_id=orig.chunk_id,
                    doc_id=orig.doc_id,
                    filename=orig.filename,
                    page_number=orig.page_number,
                    chunk_index=orig.chunk_index,
                    text=orig.text,
                )
            )
        return reranked

    async def rerank_hits(
        self,
        query: str,
        hits: list[VectorSearchHit],
        *,
        top_k: int = 4,
    ) -> list[RerankedHit]:
        """Async-safe rerank (offloads ONNX CPU compute off FastAPI's event loop)."""
        return await asyncio.to_thread(self._rerank_sync, query, hits, top_k)


async def rewrite_query(
    query: str,
    *,
    llm_generate: LLMGenerateFn,
    chat_history: list[str] | None = None,
    timeout: float = 30.0,
) -> tuple[str, float]:
    """
    Use local qwen3:4b-instruct to rewrite a conversational or follow-up query
    into a clean retrieval query. Returns (rewritten_query, latency_ms).
    """
    t0 = time.perf_counter()

    history_block = ""
    if chat_history:
        # Keep only the last 3 turns to stay fast on CPU
        recent = "\n".join(f"- {turn.strip()}" for turn in chat_history[-3:] if turn.strip())
        if recent:
            history_block = f"Recent conversation:\n{recent}\n\n"

    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{history_block}Latest user question: {query}\n\nRewritten search query:",
        },
    ]

    try:
        raw_text, _ = await llm_generate(messages, 64, timeout)
        cleaned = raw_text.strip().strip('"').strip("'").splitlines()[0].strip()
        # Sanity guard: if LLM outputs empty or rambling text, fall back safely
        if not cleaned or len(cleaned) > 250:
            cleaned = query
    except Exception as exc:
        logger.warning("Query rewrite failed (%s); falling back to original query.", exc)
        cleaned = query

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return cleaned, elapsed_ms
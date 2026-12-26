from __future__ import annotations

import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from embeddings import LocalEmbeddingClient
from reranker import FlashRankReranker, rewrite_query
from vector_store import VectorSearchHit

RAG_SYSTEM_PROMPT = """You are FDE Ops Copilot answering questions strictly from retrieved document excerpts.

Rules:
1. Use ONLY the provided sources ([S1], [S2], ...) to answer the user's question.
2. Cite your sources inline immediately after the claims they support using exact tags like [S1] or [S2].
3. If the provided sources do not contain enough information to answer, reply clearly: "I cannot answer this based on the provided documents."
4. Never invent facts, numbers, or source tags that are not in the context.
5. Keep the answer concise, accurate, and directly tied to the question."""


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(
        default=int(os.getenv("RAG_DEFAULT_TOP_K", "4")),
        ge=1,
        le=10,
    )
    score_threshold: float = Field(
        default=float(os.getenv("RAG_DEFAULT_SCORE_THRESHOLD", "0.55")),
        ge=0.0,
        le=1.0,
        description="Minimum dense-vector similarity for vector and hybrid retrieval.",
    )
    doc_id: str | None = Field(
        default=None,
        description="Optional filter to restrict retrieval to a single doc_id.",
    )
    include_chunks: bool = Field(
        default=False,
        description="Include full retrieved chunk texts for debugging.",
    )
    search_mode: Literal["hybrid", "vector", "bm25"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid' (Vector + BM25 RRF), 'vector', or 'bm25'.",
    )
    enable_rewrite: bool = Field(
        default=False,
        description="Use qwen3 to rewrite conversational/follow-up queries before retrieval.",
    )
    chat_history: list[str] = Field(
        default_factory=list,
        description="Optional prior user turns used to resolve pronouns when rewriting.",
    )
    enable_rerank: bool = Field(
        default=True,
        description="Run Stage-2 FlashRank cross-encoder reranking on retrieved candidates.",
    )
    rerank_candidates: int = Field(
        default=12,
        ge=2,
        le=30,
        description="Number of Stage-1 candidates to pull before FlashRank trims to top_k.",
    )


class RAGCitation(BaseModel):
    source_id: str  # e.g. "S1"
    doc_id: str
    filename: str
    page_number: int
    chunk_id: str
    score: float
    snippet: str
    matched_by: list[str] = Field(default_factory=list)


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    grounded: bool
    model_used: str | None = None
    citations: list[RAGCitation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved_count: int
    embed_latency_ms: float
    search_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    retrieved_chunks: list[VectorSearchHit] | None = None
    search_mode: str = "hybrid"
    rewritten_query: str | None = None
    reranked: bool = False
    rewrite_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0


# Signature expected for the LLM callback passed from main.py
# Receives (messages, max_tokens, timeout) -> returns (answer_text, model_used)
LLMGenerateFn = Callable[
    [list[dict[str, str]], int, float],
    Awaitable[tuple[str, str]],
]
SearchHitInput = VectorSearchHit | dict[str, Any]
SearchFn = Callable[..., list[dict[str, Any]]]


def _normalize_hits(
    raw_hits: list[SearchHitInput],
    search_mode: str,
) -> list[VectorSearchHit]:
    hits: list[VectorSearchHit] = []
    for index, raw_hit in enumerate(raw_hits, start=1):
        if isinstance(raw_hit, VectorSearchHit):
            hits.append(
                raw_hit.model_copy(
                    update={
                        "rank": index,
                        "matched_by": raw_hit.matched_by or [search_mode],
                    }
                )
            )
            continue

        hits.append(
            VectorSearchHit(
                rank=int(raw_hit.get("rank", index)),
                score=float(raw_hit["score"]),
                chunk_id=str(raw_hit["chunk_id"]),
                doc_id=str(raw_hit["doc_id"]),
                filename=str(raw_hit["filename"]),
                page_number=int(raw_hit.get("page_number", raw_hit.get("page", 1))),
                chunk_index=int(raw_hit.get("chunk_index", 0)),
                text=str(raw_hit["text"]),
                access_role=str(raw_hit.get("access_role", "public")),
                matched_by=list(raw_hit.get("matched_by") or [search_mode]),
            )
        )
    return hits


def build_rag_context(
    hits: list[VectorSearchHit],
    max_chars: int = 6000,
) -> tuple[str, list[VectorSearchHit]]:
    """Format top Qdrant hits into numbered [S1]..[Sn] context blocks within a char budget."""
    blocks: list[str] = []
    used_hits: list[VectorSearchHit] = []
    running_chars = 0

    for idx, hit in enumerate(hits, start=1):
        block = (
            f"[S{idx}] (File: {hit.filename}, Page {hit.page_number}, "
            f"Score: {hit.score})\n{hit.text.strip()}"
        )
        # Always include at least the top-1 chunk even if it exceeds max_chars
        if used_hits and (running_chars + len(block) > max_chars):
            break
        blocks.append(block)
        used_hits.append(hit)
        running_chars += len(block) + 2

    return "\n\n---\n\n".join(blocks), used_hits


def extract_citation_indices(
    answer: str,
    max_source_index: int,
) -> tuple[list[int], list[str]]:
    """
    Parse inline citations like [S1], [S2], or [S1, S2].
    Returns (valid_indices_in_order, invalid_tags).
    """
    valid: list[int] = []
    invalid: list[str] = []
    seen_valid: set[int] = set()
    seen_invalid: set[str] = set()

    for bracket_body in re.findall(r"\[([^\]]+)\]", answer):
        for num_str in re.findall(r"\bS(\d+)\b", bracket_body):
            idx = int(num_str)
            if 1 <= idx <= max_source_index:
                if idx not in seen_valid:
                    seen_valid.add(idx)
                    valid.append(idx)
            else:
                tag = f"S{idx}"
                if tag not in seen_invalid:
                    seen_invalid.add(tag)
                    invalid.append(tag)

    return valid, invalid


async def run_rag_query(
    req: RAGQueryRequest,
    *,
    embed_client: LocalEmbeddingClient,
    llm_generate: LLMGenerateFn,
    search_vector: SearchFn,
    search_bm25: SearchFn,
    search_hybrid: SearchFn,
    allowed_roles: list[str],
    reranker: FlashRankReranker | None = None,
) -> RAGQueryResponse:
    """Full Retrieve -> Ground -> Generate -> Verify Citation RAG pipeline."""
    t_total = time.perf_counter()

    # 0. Optional Query Rewriting (also auto-triggers if chat_history is provided)
    rewrite_ms = 0.0
    rewritten_query: str | None = None
    search_query = req.query

    if req.enable_rewrite or bool(req.chat_history):
        rewritten_query, rewrite_ms = await rewrite_query(
            req.query,
            llm_generate=llm_generate,
            chat_history=req.chat_history,
        )
        search_query = rewritten_query

    embed_ms = 0.0
    query_vector: list[float] | None = None
    if req.search_mode in ("hybrid", "vector"):
        t_embed = time.perf_counter()
        query_vector = await embed_client.embed_query(search_query)
        embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)

    t_search = time.perf_counter()
    will_rerank = req.enable_rerank and (reranker is not None)
    stage1_k = max(req.rerank_candidates, req.top_k) if will_rerank else req.top_k
    if req.search_mode == "hybrid":
        assert query_vector is not None
        raw_hits = search_hybrid(
            query_text=search_query,
            query_embedding=query_vector,
            top_k=stage1_k,
            allowed_roles=allowed_roles,
            doc_id=req.doc_id,
            prefetch_limit=max(stage1_k * 2, 20),
            score_threshold=req.score_threshold,
        )
    elif req.search_mode == "bm25":
        raw_hits = search_bm25(
            query_text=search_query,
            top_k=stage1_k,
            allowed_roles=allowed_roles,
            doc_id=req.doc_id,
        )
    else:
        assert query_vector is not None
        raw_hits = search_vector(
            query_embedding=query_vector,
            top_k=stage1_k,
            allowed_roles=allowed_roles,
            doc_id=req.doc_id,
            score_threshold=req.score_threshold,
        )

    hits = _normalize_hits(raw_hits, req.search_mode)
    search_ms = round((time.perf_counter() - t_search) * 1000.0, 2)

    if not hits:
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return RAGQueryResponse(
            query=req.query,
            answer=f"I could not find relevant information in the indexed documents using {req.search_mode} search.",
            grounded=False,
            model_used=None,
            citations=[],
            invalid_citations=[],
            retrieved_count=0,
            embed_latency_ms=embed_ms,
            search_latency_ms=search_ms,
            llm_latency_ms=0.0,
            total_latency_ms=total_ms,
            retrieved_chunks=[] if req.include_chunks else None,
            search_mode=req.search_mode,
            rewritten_query=rewritten_query,
            rewrite_latency_ms=rewrite_ms,
        )

    rerank_ms = 0.0
    did_rerank = False
    if will_rerank and reranker is not None:
        t_rerank = time.perf_counter()
        hit_by_id = {hit.chunk_id: hit for hit in hits}
        reranked_hits = await reranker.rerank_hits(
            search_query, hits, top_k=req.top_k
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)
        did_rerank = True
        hits = [
            VectorSearchHit(
                rank=r.after_rank,
                score=r.rerank_score,
                chunk_id=r.chunk_id,
                doc_id=r.doc_id,
                filename=r.filename,
                page_number=r.page_number,
                chunk_index=r.chunk_index,
                text=r.text,
                access_role=hit_by_id[r.chunk_id].access_role,
                matched_by=hit_by_id[r.chunk_id].matched_by,
            )
            for r in reranked_hits
        ]

    # 5. Build numbered context block within CPU-friendly token budget
    max_context_chars = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "6000"))
    context_text, used_hits = build_rag_context(hits, max_chars=max_context_chars)

    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{context_text}\n\n"
                f"Question: {req.query}\n\n"
                "Answer with inline citations ([S1], [S2], etc.):"
            ),
        },
    ]

    # 6. Generate grounded answer via local qwen3:4b-instruct
    max_tokens = int(os.getenv("RAG_MAX_TOKENS", "512"))
    timeout = float(os.getenv("RAG_LLM_TIMEOUT_SECONDS", "60.0"))

    t_llm = time.perf_counter()
    answer_text, model_used = await llm_generate(messages, max_tokens, timeout)
    llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)

    # 6. Extract & verify inline citations against actual retrieved chunks
    valid_indices, invalid_tags = extract_citation_indices(
        answer_text, max_source_index=len(used_hits)
    )

    citations: list[RAGCitation] = []
    for idx in valid_indices:
        h = used_hits[idx - 1]
        citations.append(
            RAGCitation(
                source_id=f"S{idx}",
                doc_id=h.doc_id,
                filename=h.filename,
                page_number=h.page_number,
                chunk_id=h.chunk_id,
                score=h.score,
                snippet=h.text[:220].replace("\n", " ").strip(),
                matched_by=h.matched_by,
            )
        )

    # Fallback: if model answered from context but forgot inline [S1] tags,
    # still expose the retrieved sources only when it didn't explicitly refuse.
    refused = "cannot answer this based on the provided documents" in answer_text.lower()
    grounded = (not refused) and (len(citations) > 0)

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    return RAGQueryResponse(
        query=req.query,
        answer=answer_text.strip(),
        grounded=grounded,
        model_used=model_used,
        citations=citations,
        invalid_citations=invalid_tags,
        retrieved_count=len(used_hits),
        embed_latency_ms=embed_ms,
        search_latency_ms=search_ms,
        llm_latency_ms=llm_ms,
        total_latency_ms=total_ms,
        retrieved_chunks=used_hits if req.include_chunks else None,
        search_mode=req.search_mode,
        rewritten_query=rewritten_query,
        reranked=did_rerank,
        rewrite_latency_ms=rewrite_ms,
        rerank_latency_ms=rerank_ms,
    )
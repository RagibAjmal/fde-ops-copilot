from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from vector_store import QdrantVectorStore, VectorSearchHit

logger = logging.getLogger("fde_ops_copilot.hybrid_search")

# Preserves ops codes (DEP-411, CONN_REFUSED, redis-cache-eu) + splits sub-tokens
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SUBTOKEN_SPLIT_RE = re.compile(r"[-_./]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "he", "her", "here", "him", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
        "she", "should", "so", "some", "that", "the", "their", "them",
        "there", "these", "they", "this", "those", "to", "us", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would", "you", "your",
    }
)


def tokenize_ops_text(text: str) -> list[str]:
    """Ops-aware tokenizer for rank-bm25 (handles exact IDs + partial sub-tokens)."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(tok)
        if any(sep in tok for sep in ("-", "_", ".", "/")):
            for part in _SUBTOKEN_SPLIT_RE.split(tok):
                if part and part not in STOPWORDS and part != tok:
                    out.append(part)
    return out


class HybridSearchHit(BaseModel):
    rank: int
    rrf_score: float
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    matched_by: list[str] = Field(default_factory=list)


class BM25Index:
    """Thin production wrapper around rank_bm25.BM25Okapi hydrated from Qdrant."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._vocab_size: int = 0

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def build(self, records: list[dict[str, Any]]) -> dict[str, int]:
        self._docs = list(records)
        tokenized_corpus = [
            tokenize_ops_text(f"{r.get('filename', '')} {r.get('text', '')}")
            for r in self._docs
        ]

        if not tokenized_corpus or not any(tokenized_corpus):
            self._bm25 = None
            self._vocab_size = 0
        else:
            self._bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
            self._vocab_size = len(self._bm25.idf)

        logger.info(
            "rank-bm25 index rebuilt: %d chunks, %d unique terms",
            len(self._docs),
            self._vocab_size,
        )
        return {"indexed_chunks": len(self._docs), "vocab_size": self._vocab_size}

    def refresh_from_vector_store(self, vector_store: QdrantVectorStore) -> dict[str, int]:
        return self.build(vector_store.get_all_chunks())

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_id: str | None = None,
        min_score: float = 0.0,
    ) -> list[VectorSearchHit]:
        if self._bm25 is None or not self._docs:
            return []

        query_terms = tokenize_ops_text(query)
        if not query_terms:
            return []

        scores = self._bm25.get_scores(query_terms)

        scored: list[tuple[float, int]] = []
        for idx, raw_score in enumerate(scores):
            score = float(raw_score)
            if score <= min_score:
                continue
            rec = self._docs[idx]
            if doc_id and rec.get("doc_id") != doc_id:
                continue
            scored.append((score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        return [
            VectorSearchHit(
                rank=rank,
                score=round(score, 4),
                chunk_id=self._docs[idx]["chunk_id"],
                doc_id=self._docs[idx]["doc_id"],
                filename=self._docs[idx]["filename"],
                page_number=self._docs[idx]["page_number"],
                chunk_index=self._docs[idx]["chunk_index"],
                text=self._docs[idx]["text"],
            )
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    vector_hits: list[VectorSearchHit],
    bm25_hits: list[VectorSearchHit],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[HybridSearchHit]:
    """Fuse Qdrant vector ranks and rank-bm25 lexical ranks via RRF."""
    merged: dict[str, dict[str, Any]] = {}

    for hit in vector_hits:
        entry = merged.setdefault(
            hit.chunk_id,
            {
                "hit": hit,
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "matched_by": [],
            },
        )
        entry["rrf_score"] += vector_weight / (rrf_k + hit.rank)
        entry["vector_rank"] = hit.rank
        entry["vector_score"] = hit.score
        entry["matched_by"].append("vector")

    for hit in bm25_hits:
        entry = merged.setdefault(
            hit.chunk_id,
            {
                "hit": hit,
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "matched_by": [],
            },
        )
        entry["rrf_score"] += bm25_weight / (rrf_k + hit.rank)
        entry["bm25_rank"] = hit.rank
        entry["bm25_score"] = hit.score
        entry["matched_by"].append("bm25")

    ranked = sorted(
        merged.values(),
        key=lambda e: (e["rrf_score"], e["vector_score"] or 0.0, e["bm25_score"] or 0.0),
        reverse=True,
    )

    return [
        HybridSearchHit(
            rank=rank,
            rrf_score=round(entry["rrf_score"], 5),
            chunk_id=entry["hit"].chunk_id,
            doc_id=entry["hit"].doc_id,
            filename=entry["hit"].filename,
            page_number=entry["hit"].page_number,
            chunk_index=entry["hit"].chunk_index,
            text=entry["hit"].text,
            vector_rank=entry["vector_rank"],
            vector_score=entry["vector_score"],
            bm25_rank=entry["bm25_rank"],
            bm25_score=entry["bm25_score"],
            matched_by=entry["matched_by"],
        )
        for rank, entry in enumerate(ranked[:top_k], start=1)
    ]
import os
import time
from typing import Any, Optional

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fde_ops_docs")
VECTOR_SIZE = 768
BM25_MODEL = "Qdrant/bm25"

_client: Optional[QdrantClient] = None


class VectorSearchHit(BaseModel):
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    access_role: str = "public"
    matched_by: list[str] = Field(default_factory=list)


def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30.0)
        ensure_collection(_client)
    return _client


def close_qdrant_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        # Payload indexes make RBAC & doc_id filtering sub-millisecond in production
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="access_role",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def _build_rbac_filter(
    allowed_roles: Optional[list[str]] = None,
    doc_id: Optional[str] = None,
) -> Optional[models.Filter]:
    must_conditions: list[models.Condition] = []
    if allowed_roles is not None:
        must_conditions.append(
            models.FieldCondition(
                key="access_role",
                match=models.MatchAny(any=allowed_roles),
            )
        )
    if doc_id:
        must_conditions.append(
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            )
        )
    return models.Filter(must=must_conditions) if must_conditions else None


def delete_document_chunks(doc_id: str) -> int:
    client = get_qdrant_client()
    count_before = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=_build_rbac_filter(doc_id=doc_id),
        exact=True,
    ).count
    if count_before > 0:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=_build_rbac_filter(doc_id=doc_id)
            ),
            wait=True,
        )
    return count_before


def upsert_document_chunks(
    doc_id: str,
    filename: str,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    access_role: str = "public",
) -> dict[str, Any]:
    client = get_qdrant_client()
    deleted = delete_document_chunks(doc_id)

    t0 = time.perf_counter()
    points: list[models.PointStruct] = []
    for chunk, vector in zip(chunks, embeddings):
        points.append(
            models.PointStruct(
                id=chunk["chunk_id"],
                vector={
                    "dense": vector,
                    "bm25": models.Document(text=chunk["text"], model=BM25_MODEL),
                },
                payload={
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": chunk.get("page", 1),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "text": chunk["text"],
                    "access_role": access_role,
                },
            )
        )

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    upsert_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "deleted_previous_chunks": deleted,
        "upserted_chunks": len(points),
        "upsert_latency_ms": upsert_ms,
    }


def _format_hits(points: list[models.ScoredPoint]) -> list[dict[str, Any]]:
    hits = []
    for rank, pt in enumerate(points, start=1):
        p = pt.payload or {}
        hits.append(
            {
                "rank": rank,
                "chunk_id": str(pt.id),
                "doc_id": p.get("doc_id", ""),
                "filename": p.get("filename", ""),
                "page": p.get("page", 1),
                "chunk_index": p.get("chunk_index", 0),
                "access_role": p.get("access_role", "public"),
                "score": round(float(pt.score), 6),
                "text": p.get("text", ""),
                "matched_by": [],
            }
        )
    return hits


def search_vector(
    query_embedding: list[float],
    top_k: int = 5,
    allowed_roles: Optional[list[str]] = None,
    doc_id: Optional[str] = None,
    score_threshold: Optional[float] = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        using="dense",
        query_filter=_build_rbac_filter(allowed_roles=allowed_roles, doc_id=doc_id),
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return _format_hits(res.points)


def search_bm25(
    query_text: str,
    top_k: int = 5,
    allowed_roles: Optional[list[str]] = None,
    doc_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(text=query_text, model=BM25_MODEL),
        using="bm25",
        query_filter=_build_rbac_filter(allowed_roles=allowed_roles, doc_id=doc_id),
        limit=top_k,
        with_payload=True,
    )
    return _format_hits(res.points)


def search_hybrid(
    query_text: str,
    query_embedding: list[float],
    top_k: int = 5,
    allowed_roles: Optional[list[str]] = None,
    doc_id: Optional[str] = None,
    prefetch_limit: int = 20,
    score_threshold: Optional[float] = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    q_filter = _build_rbac_filter(allowed_roles=allowed_roles, doc_id=doc_id)

    res = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=query_embedding,
                using="dense",
                filter=q_filter,
                limit=prefetch_limit,
                score_threshold=score_threshold,
            ),
            models.Prefetch(
                query=models.Document(text=query_text, model=BM25_MODEL),
                using="bm25",
                filter=q_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return _format_hits(res.points)


def set_document_access_role(doc_id: str, new_role: str) -> int:
    client = get_qdrant_client()
    doc_filter = _build_rbac_filter(doc_id=doc_id)
    count = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=doc_filter,
        exact=True,
    ).count
    if count > 0:
        client.set_payload(
            collection_name=COLLECTION_NAME,
            payload={"access_role": new_role},
            points=doc_filter,
            wait=True,
        )
    return count


def get_vector_store_stats() -> dict[str, Any]:
    client = get_qdrant_client()
    info = client.get_collection(COLLECTION_NAME)
    docs: dict[str, dict[str, Any]] = {}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=["doc_id", "filename", "access_role"],
            with_vectors=False,
        )
        for pt in points:
            p = pt.payload or {}
            did = p.get("doc_id", "unknown")
            if did not in docs:
                docs[did] = {
                    "doc_id": did,
                    "filename": p.get("filename", ""),
                    "access_role": p.get("access_role", "public"),
                    "chunk_count": 0,
                }
            docs[did]["chunk_count"] += 1
        if offset is None:
            break

    return {
        "qdrant_url": QDRANT_URL,
        "collection": COLLECTION_NAME,
        "vector_size": VECTOR_SIZE,
        "hybrid_mode": "qdrant_native_rrf_bm25",
        "total_chunks": info.points_count or 0,
        "indexed_documents": len(docs),
        "documents": list(docs.values()),
    }
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from chunker import TextChunk

logger = logging.getLogger("fde_ops_copilot.vector_store")


class VectorSearchHit(BaseModel):
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str


class QdrantVectorStore:
  
    def __init__(
        self,
        path: str | None = None,
        collection_name: str | None = None,
        vector_size: int = 768,
    ) -> None:
        self.path = path or os.getenv("QDRANT_PATH", "./qdrant_data")
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION", "fde_ops_docs"
        )
        self.vector_size = vector_size
        self._client: QdrantClient | None = None

    def init(self) -> None:
        """Open local Qdrant storage and ensure the collection exists."""
        if self._client is not None:
            return

        Path(self.path).mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=self.path)
        self.ensure_collection(self.vector_size)
        logger.info(
            "Embedded Qdrant initialized at '%s' (collection='%s')",
            self.path,
            self.collection_name,
        )

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self.init()
        assert self._client is not None
        return self._client

    def close(self) -> None:
        """Release the Windows file lock cleanly on FastAPI shutdown/reload."""
        if self._client is not None:
            try:
                self._client.close()
                logger.info("Embedded Qdrant client closed cleanly.")
            finally:
                self._client = None

    def ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, distance=COSINE)",
                self.collection_name,
                vector_size,
            )

    def delete_document(self, doc_id: str) -> int:
        """Remove all indexed chunks belonging to a single doc_id."""
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id),
                )
            ]
        )
        before = self.client.count(
            collection_name=self.collection_name,
            count_filter=doc_filter,
            exact=True,
        ).count

        if before > 0:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=doc_filter),
                wait=True,
            )
        return before

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        vectors: list[list[float]],
        *,
        replace_doc: bool = True,
    ) -> dict[str, int]:
        """Store chunk vectors and citation metadata in Qdrant."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")
        if not chunks:
            return {"deleted_previous": 0, "upserted": 0}

        dim = len(vectors[0])
        self.ensure_collection(dim)

        deleted_previous = 0
        if replace_doc:
            unique_doc_ids = {c.doc_id for c in chunks}
            for doc_id in unique_doc_ids:
                deleted_previous += self.delete_document(doc_id)

        points = [
            models.PointStruct(
                id=chunk.chunk_id,  # deterministic UUID5 from chunker.py
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "char_count": chunk.char_count,
                    "file_type": chunk.metadata.get("file_type", ""),
                    "access_role": chunk.metadata.get("access_role", "public"),
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return {"deleted_previous": deleted_previous, "upserted": len(points)}

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        doc_id: str | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchHit]:
        """Run cosine similarity search using Qdrant's modern query_points API."""
        conditions: list[models.Condition] = []
        if doc_id:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id),
                )
            )

        query_filter = models.Filter(must=conditions) if conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        hits: list[VectorSearchHit] = []
        for idx, pt in enumerate(response.points, start=1):
            payload = pt.payload or {}
            hits.append(
                VectorSearchHit(
                    rank=idx,
                    score=round(float(pt.score), 4),
                    chunk_id=str(pt.id),
                    doc_id=str(payload.get("doc_id", "")),
                    filename=str(payload.get("filename", "")),
                    page_number=int(payload.get("page_number", 0)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                )
            )
        return hits

    def get_stats(self) -> dict[str, Any]:
        """Summarize total stored chunks and per-document chunk counts."""
        total_points = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        ).count

        docs: dict[str, dict[str, Any]] = {}
        next_offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=next_offset,
                with_payload=["doc_id", "filename"],
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                d_id = str(payload.get("doc_id", "unknown"))
                if d_id not in docs:
                    docs[d_id] = {
                        "doc_id": d_id,
                        "filename": str(payload.get("filename", "unknown")),
                        "chunk_count": 0,
                    }
                docs[d_id]["chunk_count"] += 1

            if next_offset is None:
                break

        return {
            "storage_path": self.path,
            "collection": self.collection_name,
            "vector_size": self.vector_size,
            "total_chunks": total_points,
            "indexed_documents": len(docs),
            "documents": list(docs.values()),
        }

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Scroll all chunk payloads (without vectors) to hydrate the in-memory BM25 index."""
        records: list[dict[str, Any]] = []
        next_offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                records.append(
                    {
                        "chunk_id": str(pt.id),
                        "doc_id": str(payload.get("doc_id", "")),
                        "filename": str(payload.get("filename", "")),
                        "page_number": int(payload.get("page_number", 0)),
                        "chunk_index": int(payload.get("chunk_index", 0)),
                        "access_role": str(payload.get("access_role", "public")),
                        "text": str(payload.get("text", "")),
                    }
                )

            if next_offset is None:
                break

        return records
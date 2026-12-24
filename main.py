import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from db import DB_PATH, init_db
from extractor import IncidentReport, extract_structured
from llm_client import LLMCallMetrics, LLMUpstreamError, ResilientLLMClient
from middleware import rate_limit_middleware, request_logging_middleware
from tools import run_tool_assistant
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from doc_parser import ParsedDocument, SUPPORTED_EXTENSIONS, parse_document

import json
import os
import time
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from chunker import ChunkingResult, chunk_parsed_document
from embeddings import (
    EmbeddingUpstreamError,
    LocalEmbeddingClient,
    cosine_similarity,
)

from vector_store import QdrantVectorStore, VectorSearchHit
from rag import RAGQueryRequest, RAGQueryResponse, run_rag_query
from hybrid_search import BM25Index, HybridSearchHit, reciprocal_rank_fusion

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b-instruct")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL") or None
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = SUPPORTED_EXTENSIONS
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

STATIC_DIR = Path("static")
UPLOADS_DIR = Path("uploads")  # reuse your existing uploads Path constant if already defined

embed_client = LocalEmbeddingClient()

vector_store = QdrantVectorStore()

bm25_index = BM25Index()

llm = ResilientLLMClient(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    primary_model=LLM_MODEL,
    fallback_model=LLM_FALLBACK_MODEL,
    timeout_seconds=LLM_TIMEOUT_SECONDS,
    max_retries=LLM_MAX_RETRIES,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    vector_store.init()
    bm25_index.refresh_from_vector_store(vector_store)
    try:
        yield
    finally:
        vector_store.close()

app = FastAPI(title="FDE Ops Copilot", version="0.12.0", lifespan=lifespan)

app.middleware("http")(rate_limit_middleware)
app.middleware("http")(request_logging_middleware)


@app.exception_handler(LLMUpstreamError)
async def llm_upstream_error_handler(_: Request, exc: LLMUpstreamError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.message,
            "code": exc.code,
            "retryable": exc.retryable,
        },
    )


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    metrics: LLMCallMetrics


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int
    char_count: int
    warnings: list[str]
    preview: str

class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int
    char_count: int

class ExtractTextRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000)


class ExtractionResponse(BaseModel):
    doc_id: str | None = None
    attempts: int
    data: IncidentReport
    metrics: LLMCallMetrics


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)


class AssistantQueryResponse(BaseModel):
    answer: str
    tool_calls: list[dict[str, Any]]
    metrics: LLMCallMetrics

class ChunkPreviewRequest(BaseModel):
    chunk_size: int = Field(
        default=int(os.getenv("CHUNK_SIZE", "1000")),
        ge=100,
        le=4000,
    )
    chunk_overlap: int = Field(
        default=int(os.getenv("CHUNK_OVERLAP", "150")),
        ge=0,
        le=1000,
    )


class EmbedTestRequest(ChunkPreviewRequest):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class EmbedMatch(BaseModel):
    rank: int
    score: float
    chunk_id: str
    page_number: int
    chunk_index: int
    char_count: int
    text_preview: str


class EmbedTestResponse(BaseModel):
    doc_id: str
    filename: str
    embedding_model: str
    dimensions: int
    total_chunks: int
    query: str
    embed_latency_ms: float
    matches: list[EmbedMatch]

class IndexDocumentResponse(BaseModel):
    doc_id: str
    filename: str
    total_pages: int
    total_chunks: int
    deleted_previous_chunks: int
    upserted_chunks: int
    dimensions: int
    embed_latency_ms: float
    upsert_latency_ms: float


class VectorSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_id: str | None = Field(
        default=None,
        description="Optional filter to search within one specific document.",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine score (e.g., 0.55 for nomic-embed-text).",
    )


class VectorSearchResponse(BaseModel):
    query: str
    top_k: int
    doc_id_filter: str | None
    score_threshold: float | None
    embed_latency_ms: float
    search_latency_ms: float
    total_hits: int
    hits: list[VectorSearchHit]


async def _index_single_doc(
    doc_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> IndexDocumentResponse:
    parsed = _load_parsed_sidecar(doc_id)
    chunked = chunk_parsed_document(
        parsed,
        doc_id=doc_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunked.chunks:
        raise HTTPException(
            status_code=400,
            detail=f"Document '{doc_id}' produced zero non-empty chunks.",
        )

    t0 = time.perf_counter()
    vectors = await embed_client.embed_documents([c.text for c in chunked.chunks])
    embed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    result = vector_store.upsert_chunks(chunked.chunks, vectors, replace_doc=True)
    bm25_index.refresh_from_vector_store(vector_store)
    upsert_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    return IndexDocumentResponse(
        doc_id=chunked.doc_id,
        filename=chunked.filename,
        total_pages=chunked.total_pages,
        total_chunks=chunked.total_chunks,
        deleted_previous_chunks=result["deleted_previous"],
        upserted_chunks=result["upserted"],
        dimensions=len(vectors[0]),
        embed_latency_ms=embed_ms,
        upsert_latency_ms=upsert_ms,
    )


def _load_parsed_sidecar(doc_id: str) -> dict:
    # Prevent path traversal on doc_id
    safe_id = Path(doc_id).name
    sidecar = UPLOADS_DIR / f"{safe_id}.parsed.json"
    if not sidecar.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Parsed sidecar not found for doc_id='{safe_id}'. Upload the file first.",
        )
    return json.loads(sidecar.read_text(encoding="utf-8"))

@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "primary_model": LLM_MODEL,
        "fallback_model": LLM_FALLBACK_MODEL,
        "db_ready": DB_PATH.exists(),
    }


@app.get("/metrics")
async def metrics():
    metrics = llm.get_stats()
    metrics.update(embed_client.metrics.snapshot())
    return metrics


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    completion, call_metrics = await llm.chat_completion(
        messages=[
            {"role": "system", "content": "You are a concise enterprise operations assistant."},
            {"role": "user", "content": req.message},
        ],
        temperature=0.2,
    )
    return ChatResponse(
        reply=completion.choices[0].message.content or "",
        metrics=call_metrics,
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    stream, model_used = await llm.chat_completion_stream(
        messages=[
            {"role": "system", "content": "You are a concise enterprise operations assistant."},
            {"role": "user", "content": req.message},
        ]
    )

    async def event_generator():
        try:
            async for chunk in stream:
                token = chunk.choices[0].delta.content
                if token:
                    yield f"data: {json.dumps({'token': token, 'model': model_used})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "untitled.txt").name
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    doc_id = uuid.uuid4().hex[:8]
    try:
        parsed = parse_document(filename=safe_name, raw_bytes=raw_bytes, doc_id=doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}")

    # Save raw original + structured page-numbered JSON sidecar for RAG indexing
    (UPLOAD_DIR / f"{doc_id}_{safe_name}").write_bytes(raw_bytes)
    (UPLOAD_DIR / f"{doc_id}.parsed.json").write_text(
        parsed.model_dump_json(indent=2), encoding="utf-8"
    )

    first_preview = parsed.pages[0].text[:250] if parsed.pages else ""
    return UploadResponse(
        doc_id=doc_id,
        filename=safe_name,
        file_type=parsed.file_type,
        size_bytes=len(raw_bytes),
        page_count=parsed.page_count,
        char_count=parsed.char_count,
        warnings=parsed.warnings,
        preview=first_preview,
    )

@app.post("/documents/{doc_id}/chunk-preview", response_model=ChunkingResult, tags=["RAG Prep"])
async def preview_document_chunks(doc_id: str, req: ChunkPreviewRequest):
    """Inspect deterministic page-aware chunks and overlap before indexing."""
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap must be less than chunk_size.")

    parsed = _load_parsed_sidecar(doc_id)
    return chunk_parsed_document(
        parsed,
        doc_id=doc_id,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
    )


@app.post("/documents/{doc_id}/embed-test", response_model=EmbedTestResponse, tags=["RAG Prep"])
async def test_document_embeddings(doc_id: str, req: EmbedTestRequest):
    """
    Day 10 verification endpoint: chunks a parsed document, embeds chunks + query
    via Ollama nomic-embed-text, and ranks top-K matches with pure-Python cosine similarity.
    """
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap must be less than chunk_size.")

    parsed = _load_parsed_sidecar(doc_id)
    chunked = chunk_parsed_document(
        parsed,
        doc_id=doc_id,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
    )
    if not chunked.chunks:
        raise HTTPException(status_code=400, detail="Document produced zero non-empty chunks.")

    t0 = time.perf_counter()
    chunk_vectors = await embed_client.embed_documents([c.text for c in chunked.chunks])
    query_vector = await embed_client.embed_query(req.query)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    scored = [
        (cosine_similarity(query_vector, vec), chunk)
        for chunk, vec in zip(chunked.chunks, chunk_vectors)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)

    matches = [
        EmbedMatch(
            rank=idx + 1,
            score=round(score, 4),
            chunk_id=chunk.chunk_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            char_count=chunk.char_count,
            text_preview=chunk.text[:300],
        )
        for idx, (score, chunk) in enumerate(scored[: req.top_k])
    ]

    return EmbedTestResponse(
        doc_id=chunked.doc_id,
        filename=chunked.filename,
        embedding_model=embed_client.model,
        dimensions=len(query_vector),
        total_chunks=chunked.total_chunks,
        query=req.query,
        embed_latency_ms=elapsed_ms,
        matches=matches,
    )

@app.get("/documents", response_model=list[DocumentSummary])
async def list_documents():
    docs: list[DocumentSummary] = []
    for meta_file in sorted(UPLOAD_DIR.glob("*.parsed.json")):
        parsed = ParsedDocument.model_validate_json(meta_file.read_text(encoding="utf-8"))
        docs.append(
            DocumentSummary(
                doc_id=parsed.doc_id,
                filename=parsed.filename,
                file_type=parsed.file_type,
                page_count=parsed.page_count,
                char_count=parsed.char_count,
            )
        )
    return docs


@app.post("/documents/{doc_id}/extract", response_model=ExtractionResponse)
async def extract_from_document(doc_id: str):
    if not re.fullmatch(r"[a-f0-9]{8}", doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")

    parsed_path = UPLOAD_DIR / f"{doc_id}.parsed.json"
    if parsed_path.exists():
        parsed = ParsedDocument.model_validate_json(parsed_path.read_text(encoding="utf-8"))
        # Cap length for single-shot extraction; full-length docs use RAG (Days 10-12)
        text = "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in parsed.pages
        )[:12000]
    else:
        matches = list(UPLOAD_DIR.glob(f"{doc_id}_*"))
        if not matches:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        text = matches[0].read_text(encoding="utf-8")[:12000]

    try:
        report, attempts, call_metrics = await extract_structured(
            llm=llm,
            text=text,
            schema_cls=IncidentReport,
        )
        return ExtractionResponse(
            doc_id=doc_id,
            attempts=attempts,
            data=report,
            metrics=call_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

@app.post("/extract", response_model=ExtractionResponse)
async def extract_from_text(req: ExtractTextRequest):
    try:
        report, attempts, call_metrics = await extract_structured(
            llm=llm,
            text=req.text,
            schema_cls=IncidentReport,
        )
        return ExtractionResponse(
            attempts=attempts,
            data=report,
            metrics=call_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/assistant/query", response_model=AssistantQueryResponse)
async def assistant_query(req: AssistantQueryRequest):
    try:
        answer, tool_trace, call_metrics = await run_tool_assistant(
            llm=llm,
            user_query=req.query,
        )
        return AssistantQueryResponse(
            answer=answer,
            tool_calls=tool_trace,
            metrics=call_metrics,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=504, detail=str(exc))

@app.post(
    "/documents/{doc_id}/index",
    response_model=IndexDocumentResponse,
    tags=["RAG Vector Store"],
)
async def index_document(doc_id: str, req: ChunkPreviewRequest = ChunkPreviewRequest()):
    """Chunk, embed, and persist a parsed document into embedded Qdrant (./qdrant_data)."""
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(
            status_code=422, detail="chunk_overlap must be less than chunk_size."
        )
    return await _index_single_doc(doc_id, req.chunk_size, req.chunk_overlap)


@app.post("/documents/index-all", tags=["RAG Vector Store"])
async def index_all_documents(req: ChunkPreviewRequest = ChunkPreviewRequest()):
    """Index every *.parsed.json sidecar currently present in uploads/."""
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(
            status_code=422, detail="chunk_overlap must be less than chunk_size."
        )

    sidecars = sorted(UPLOADS_DIR.glob("*.parsed.json"))
    if not sidecars:
        return {"indexed_count": 0, "results": []}

    results = []
    for sidecar in sidecars:
        doc_id = sidecar.name.removesuffix(".parsed.json")
        res = await _index_single_doc(doc_id, req.chunk_size, req.chunk_overlap)
        results.append(res.model_dump())

    return {"indexed_count": len(results), "results": results}


@app.get("/vector-store/stats", tags=["RAG Vector Store"])
async def get_vector_store_stats():
    """Inspect all documents and chunk counts currently persisted in ./qdrant_data."""
    return vector_store.get_stats()


@app.delete("/documents/{doc_id}/index", tags=["RAG Vector Store"])
async def delete_document_index(doc_id: str):
    """Remove a document's vectors from Qdrant (keeps raw file in uploads/)."""
    deleted = vector_store.delete_document(doc_id)
    bm25_index.refresh_from_vector_store(vector_store)
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No indexed chunks found in Qdrant for doc_id='{doc_id}'.",
        )
    return {"doc_id": doc_id, "deleted_chunks": deleted}


@app.post(
    "/search/vector",
    response_model=VectorSearchResponse,
    tags=["RAG Vector Store"],
)
async def search_vectors(req: VectorSearchRequest):
    """Embed only the query and search all persisted chunks in embedded Qdrant."""
    t0 = time.perf_counter()
    query_vector = await embed_client.embed_query(req.query)
    embed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    hits = vector_store.search(
        query_vector,
        top_k=req.top_k,
        doc_id=req.doc_id,
        score_threshold=req.score_threshold,
    )
    search_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    return VectorSearchResponse(
        query=req.query,
        top_k=req.top_k,
        doc_id_filter=req.doc_id,
        score_threshold=req.score_threshold,
        embed_latency_ms=embed_ms,
        search_latency_ms=search_ms,
        total_hits=len(hits),
        hits=hits,
    )

async def _rag_llm_generate(
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,  # kept to match rag.py callback; llm manages timeout internally
) -> tuple[str, str]:
    """Bridge rag.py to your ResilientLLMClient instance (`llm`)."""
    result = await llm.chat_completion(
        messages=messages,
        temperature=0.1,
        max_tokens=max_tokens,
    )

    fallback_model = getattr(llm, "primary_model", "qwen3:4b-instruct")

    # Case 1: returns a tuple, e.g. (ChatCompletion | str, LLMCallMetrics)
    if isinstance(result, tuple):
        payload, meta = result[0], result[1]
        if hasattr(payload, "choices"):
            text = payload.choices[0].message.content or ""
        else:
            text = str(getattr(payload, "content", getattr(payload, "text", payload)))
        model_name = (
            getattr(meta, "model", None)
            or getattr(payload, "model", None)
            or fallback_model
        )
        return text, str(model_name)

    # Case 2: returns raw OpenAI ChatCompletion
    if hasattr(result, "choices"):
        text = result.choices[0].message.content or ""
        model_name = getattr(result, "model", None) or fallback_model
        return text, str(model_name)

    # Case 3: returns a custom response object/dataclass
    text = str(getattr(result, "content", getattr(result, "text", result)))
    model_name = getattr(result, "model", None) or fallback_model
    return text, str(model_name)

@app.post("/rag/query", response_model=RAGQueryResponse, tags=["RAG"])
async def rag_query(req: RAGQueryRequest):
    """
    End-to-end cited RAG:
    1) Embed query with nomic-embed-text
    2) Retrieve top-K chunks from embedded Qdrant
    3) Fast-refuse if 0 hits pass threshold
    4) Generate grounded answer with qwen3:4b-instruct + verified [S#] citations
    """
    return await run_rag_query(
        req,
        embed_client=embed_client,
        vector_store=vector_store,
        llm_generate=_rag_llm_generate,
        bm25_index=bm25_index,
    )

class BM25SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_id: str | None = None


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_id: str | None = None
    score_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=5.0)


class HybridSearchResponse(BaseModel):
    query: str
    top_k: int
    vector_candidates: int
    bm25_candidates: int
    embed_latency_ms: float
    search_latency_ms: float
    total_hits: int
    hits: list[HybridSearchHit]


@app.post("/search/bm25", tags=["RAG Vector Store"])
async def search_bm25(req: BM25SearchRequest):
    """Pure-Python lexical Okapi BM25 search (0 ms embedding overhead)."""
    t0 = time.perf_counter()
    hits = bm25_index.search(req.query, top_k=req.top_k, doc_id=req.doc_id)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": req.query,
        "indexed_chunks": bm25_index.doc_count,
        "vocab_size": bm25_index.vocab_size,
        "search_latency_ms": elapsed_ms,
        "total_hits": len(hits),
        "hits": hits,
    }


@app.post(
    "/search/hybrid",
    response_model=HybridSearchResponse,
    tags=["RAG Vector Store"],
)
async def search_hybrid(req: HybridSearchRequest):
    """Combine Qdrant semantic vector search + BM25 lexical search via RRF."""
    t_embed = time.perf_counter()
    query_vector = await embed_client.embed_query(req.query)
    embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)

    t_search = time.perf_counter()
    candidate_k = max(req.top_k * 2, 10)
    vector_hits = vector_store.search(
        query_vector,
        top_k=candidate_k,
        doc_id=req.doc_id,
        score_threshold=req.score_threshold,
    )
    bm25_hits = bm25_index.search(
        req.query,
        top_k=candidate_k,
        doc_id=req.doc_id,
    )
    fused = reciprocal_rank_fusion(
        vector_hits,
        bm25_hits,
        top_k=req.top_k,
        rrf_k=req.rrf_k,
        vector_weight=req.vector_weight,
        bm25_weight=req.bm25_weight,
    )
    search_ms = round((time.perf_counter() - t_search) * 1000.0, 2)

    return HybridSearchResponse(
        query=req.query,
        top_k=req.top_k,
        vector_candidates=len(vector_hits),
        bm25_candidates=len(bm25_hits),
        embed_latency_ms=embed_ms,
        search_latency_ms=search_ms,
        total_hits=len(fused),
        hits=fused,
    )
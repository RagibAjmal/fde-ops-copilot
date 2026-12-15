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

llm = ResilientLLMClient(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    primary_model=LLM_MODEL,
    fallback_model=LLM_FALLBACK_MODEL,
    timeout_seconds=LLM_TIMEOUT_SECONDS,
    max_retries=LLM_MAX_RETRIES,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="FDE Ops Copilot", version="0.9.0", lifespan=lifespan)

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
    return llm.get_stats()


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
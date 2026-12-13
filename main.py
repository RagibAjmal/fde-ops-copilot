import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

import re
from extractor import IncidentReport, extract_structured
from middleware import rate_limit_middleware, request_logging_middleware
from typing import Any
from tools import run_tool_assistant
from contextlib import asynccontextmanager
from db import DB_PATH, init_db

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {".txt", ".md", ".csv"}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="FDE Ops Copilot", version="0.6.0", lifespan=lifespan)

app.middleware("http")(rate_limit_middleware)
app.middleware("http")(request_logging_middleware)

client = AsyncOpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, max_retries=0)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    model: str


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    size_bytes: int
    char_count: int
    preview: str

class ExtractTextRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000)


class ExtractionResponse(BaseModel):
    doc_id: str | None = None
    model: str
    attempts: int
    data: IncidentReport

class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)


class AssistantQueryResponse(BaseModel):
    answer: str
    model: str
    tool_calls: list[dict[str, Any]]

@app.get("/health")
async def health():
    return {"status": "ok", "model": LLM_MODEL, "db_ready": DB_PATH.exists()}

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        completion = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a concise enterprise operations assistant."},
                {"role": "user", "content": req.message},
            ],
        )
        return ChatResponse(
            reply=completion.choices[0].message.content or "",
            model=LLM_MODEL,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_generator():
        try:
            stream = await client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a concise enterprise operations assistant."},
                    {"role": "user", "content": req.message},
                ],
                stream=True,
            )
            async for chunk in stream:
                token = chunk.choices[0].delta.content
                if token:
                    yield f"data: {json.dumps({'token': token})}\n\n"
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
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit.")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be valid UTF-8 text.")

    doc_id = uuid.uuid4().hex[:8]
    saved_path = UPLOAD_DIR / f"{doc_id}_{safe_name}"
    saved_path.write_bytes(raw_bytes)

    return UploadResponse(
        doc_id=doc_id,
        filename=safe_name,
        size_bytes=len(raw_bytes),
        char_count=len(text),
        preview=text[:200],
    )

@app.post("/extract", response_model=ExtractionResponse)
async def extract_from_text(req: ExtractTextRequest):
    try:
        report, attempts = await extract_structured(
            client=client,
            model=LLM_MODEL,
            text=req.text,
            schema_cls=IncidentReport,
        )
        return ExtractionResponse(
            model=LLM_MODEL,
            attempts=attempts,
            data=report,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}")


@app.post("/documents/{doc_id}/extract", response_model=ExtractionResponse)
async def extract_from_document(doc_id: str):
    if not re.fullmatch(r"[a-f0-9]{8}", doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")

    matches = list(UPLOAD_DIR.glob(f"{doc_id}_*"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    text = matches[0].read_text(encoding="utf-8")

    try:
        report, attempts = await extract_structured(
            client=client,
            model=LLM_MODEL,
            text=text,
            schema_cls=IncidentReport,
        )
        return ExtractionResponse(
            doc_id=doc_id,
            model=LLM_MODEL,
            attempts=attempts,
            data=report,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}")

@app.post("/assistant/query", response_model=AssistantQueryResponse)
async def assistant_query(req: AssistantQueryRequest):
    try:
        answer, tool_trace = await run_tool_assistant(
            client=client,
            model=LLM_MODEL,
            user_query=req.query,
        )
        return AssistantQueryResponse(
            answer=answer,
            model=LLM_MODEL,
            tool_calls=tool_trace,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=504, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Assistant failed: {exc}")
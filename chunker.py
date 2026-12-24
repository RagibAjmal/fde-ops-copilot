from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

CHUNK_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")

# Fixes pypdf line-wrap hyphens like "per‑\ncent" -> "percent" before splitting
_PDF_LINEBREAK_HYPHEN_RE = re.compile(r"([A-Za-z])[\-\u2010\u2011\u00ad]\s*\n\s*([a-z])")


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    char_count: int
    est_tokens: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkingResult(BaseModel):
    doc_id: str
    filename: str
    chunk_size: int
    chunk_overlap: int
    total_pages: int
    total_chunks: int
    avg_chunk_chars: float
    chunks: list[TextChunk]


def make_chunk_id(doc_id: str, page_number: int, chunk_index: int) -> str:
    """Deterministic UUID5 so Qdrant upserts remain idempotent."""
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, f"{doc_id}:p{page_number}:c{chunk_index}"))


def normalize_page_text(text: str) -> str:
    """Normalize line endings and repair PDF line-break hyphenated words."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _PDF_LINEBREAK_HYPHEN_RE.sub(r"\1\2", normalized)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def chunk_parsed_document(
    parsed_doc: Any,
    *,
    doc_id: str | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    extra_metadata: dict[str, Any] | None = None,
) -> ChunkingResult:
    """
    Production chunker powered by langchain-text-splitters.
    Preserves per-page boundaries for accurate [filename, Page X] citations.
    """
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    resolved_doc_id = doc_id or _get_field(parsed_doc, "doc_id")
    if not resolved_doc_id:
        raise ValueError("doc_id is required when not present on parsed_doc.")

    filename = _get_field(parsed_doc, "filename", "unknown")
    file_type = _get_field(parsed_doc, "file_type") or _get_field(parsed_doc, "extension") or ""
    pages = _get_field(parsed_doc, "pages", []) or []

    # Production recursive splitter: tries ["\n\n", "\n", " ", ""] in order
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in pages:
        page_num = int(_get_field(page, "page_number", 1))
        page_text = normalize_page_text(_get_field(page, "text", "") or "")
        if not page_text.strip():
            continue

        lc_docs = splitter.create_documents([page_text])
        for lc_doc in lc_docs:
            chunk_text = lc_doc.page_content.strip()
            if not chunk_text:
                continue

            char_start = max(0, int(lc_doc.metadata.get("start_index", 0)))
            char_end = char_start + len(chunk_text)

            meta = {
                "doc_id": resolved_doc_id,
                "filename": filename,
                "file_type": file_type,
                "page_number": page_num,
                "chunk_index": global_idx,
            }
            if extra_metadata:
                meta.update(extra_metadata)

            chunks.append(
                TextChunk(
                    chunk_id=make_chunk_id(resolved_doc_id, page_num, global_idx),
                    doc_id=resolved_doc_id,
                    filename=filename,
                    page_number=page_num,
                    chunk_index=global_idx,
                    char_start=char_start,
                    char_end=char_end,
                    char_count=len(chunk_text),
                    est_tokens=max(1, round(len(chunk_text) / 4)),
                    text=chunk_text,
                    metadata=meta,
                )
            )
            global_idx += 1

    avg_chars = (
        round(sum(c.char_count for c in chunks) / len(chunks), 1) if chunks else 0.0
    )

    return ChunkingResult(
        doc_id=resolved_doc_id,
        filename=filename,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_pages=len(pages),
        total_chunks=len(chunks),
        avg_chunk_chars=avg_chars,
        chunks=chunks,
    )
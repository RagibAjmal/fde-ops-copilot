from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field

# Fixed namespace for deterministic Qdrant-compatible chunk UUIDs
CHUNK_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")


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
    """Deterministic UUID5 so Day 11 Qdrant upserts are idempotent."""
    key = f"{doc_id}:p{page_number}:c{chunk_index}"
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, key))


def _find_split_point(text: str, start: int, hard_end: int) -> int:
    """Find the cleanest split boundary in the second half of [start, hard_end]."""
    min_split = start + int((hard_end - start) * 0.5)
    window = text[min_split:hard_end]

    # 1. Paragraph break
    idx = window.rfind("\n\n")
    if idx != -1:
        return min_split + idx + 2

    # 2. Line break (preserves CSV rows and Markdown bullets)
    idx = window.rfind("\n")
    if idx != -1:
        return min_split + idx + 1

    # 3. Sentence boundary
    best_sent = -1
    for sep in (". ", "? ", "! "):
        pos = window.rfind(sep)
        if pos > best_sent:
            best_sent = pos
    if best_sent != -1:
        return min_split + best_sent + 1  # keep punctuation with current chunk

    # 4. Word boundary
    idx = window.rfind(" ")
    if idx != -1:
        return min_split + idx

    # 5. Hard fallback (unbroken strings like stack traces or tokens)
    return hard_end


def split_page_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[tuple[int, int, str]]:
    """Split a single page into overlapping (char_start, char_end, chunk_text) tuples."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    n = len(normalized)
    if not normalized.strip():
        return []

    spans: list[tuple[int, int, str]] = []
    cursor = 0

    while cursor < n:
        hard_end = min(cursor + chunk_size, n)
        end = n if hard_end == n else _find_split_point(normalized, cursor, hard_end)

        raw = normalized[cursor:end]
        cleaned = raw.strip()
        if cleaned:
            leading_ws = len(raw) - len(raw.lstrip())
            trailing_ws = len(raw) - len(raw.rstrip())
            spans.append((cursor + leading_ws, end - trailing_ws, cleaned))

        if end >= n:
            break

        next_cursor = max(end - chunk_overlap, cursor + 1)
        # Snap overlap start forward to a word boundary so chunks don't start mid-word
        if 0 < next_cursor < end and not normalized[next_cursor - 1].isspace():
            space_pos = normalized.find(" ", next_cursor, end)
            if space_pos != -1 and space_pos + 1 < end:
                next_cursor = space_pos + 1

        cursor = next_cursor

    return spans


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def chunk_parsed_document(
    parsed_doc: Any,
    *,
    doc_id: str | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    extra_metadata: dict[str, Any] | None = None,
) -> ChunkingResult:
    """
    Convert a ParsedDocument (Pydantic model or parsed sidecar dict) into TextChunks.
    Compatible with doc_parser.ParsedDocument and uploads/{doc_id}.parsed.json.
    """
    resolved_doc_id = doc_id or _get_field(parsed_doc, "doc_id")
    if not resolved_doc_id:
        raise ValueError("doc_id is required when not present on parsed_doc.")

    filename = _get_field(parsed_doc, "filename", "unknown")
    file_type = _get_field(parsed_doc, "file_type") or _get_field(parsed_doc, "extension") or ""
    pages = _get_field(parsed_doc, "pages", []) or []

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in pages:
        page_num = int(_get_field(page, "page_number", 1))
        page_text = _get_field(page, "text", "") or ""

        page_spans = split_page_text(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for char_start, char_end, chunk_text in page_spans:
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
        round(sum(c.char_count for c in chunks) / len(chunks), 1)
        if chunks
        else 0.0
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
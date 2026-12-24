import csv
import io
import re
from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".pdf"}
CSV_ROWS_PER_PAGE = 25


class ParsedPage(BaseModel):
    page_number: int
    text: str


class ParsedDocument(BaseModel):
    doc_id: str = ""
    filename: str
    file_type: str
    page_count: int
    char_count: int
    warnings: list[str]
    pages: list[ParsedPage]


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(raw_bytes: bytes) -> tuple[list[ParsedPage], list[str]]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[ParsedPage] = []
    warnings: list[str] = []

    if len(reader.pages) == 0:
        raise ValueError("PDF has 0 pages.")

    for idx, page in enumerate(reader.pages, start=1):
        extracted = _normalize_text(page.extract_text() or "")
        if not extracted:
            warnings.append(
                f"Page {idx} has no extractable text (possibly scanned image or blank)."
            )
            continue
        pages.append(ParsedPage(page_number=idx, text=extracted))

    if not pages:
        raise ValueError(
            "PDF contains no extractable text. Scanned/image-only PDFs require OCR."
        )
    return pages, warnings

def _detect_csv_delimiter(sample: str) -> str:
    """Detect common delimiters (comma, tab, semicolon, pipe) with comma fallback."""
    try:
        dialect = csv.Sniffer().sniff(sample[:4096], delimiters=",\t;|")
        return dialect.delimiter
    except csv.Error:
        # Fallback heuristic on first line if Sniffer fails on tiny 1-2 row files
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        for delim in ("\t", ",", ";", "|"):
            if delim in first_line:
                return delim
        return ","

def _parse_csv(raw_bytes: bytes) -> tuple[list[ParsedPage], list[str]]:
    # utf-8-sig automatically strips the UTF-8 BOM that Excel adds on Windows
    raw_text = raw_bytes.decode("utf-8-sig")
    delimiter = _detect_csv_delimiter(raw_text)
    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delimiter)

    # Clean column headers
    if reader.fieldnames:
        reader.fieldnames = [h.strip() for h in reader.fieldnames if h is not None]

    # When formatting each row, skip empty rows and strip values:
    # pairs = [f"{k}: {(v or '').strip()}" for k, v in row.items() if k]

    if not reader.fieldnames:
        raise ValueError("CSV file is missing a header row.")

    headers = [h.strip() for h in reader.fieldnames if h and h.strip()]
    formatted_rows: list[str] = []
    warnings: list[str] = []

    for row_num, row in enumerate(reader, start=1):
        pairs = []
        for col, val in row.items():
            if col is None:
                continue
            clean_val = (val or "").strip()
            if clean_val:
                pairs.append(f"{col.strip()}: {clean_val}")
        if pairs:
            formatted_rows.append(f"Row {row_num} | " + " | ".join(pairs))

    if not formatted_rows:
        raise ValueError("CSV file has headers but no non-empty data rows.")

    # Group rows into logical pages so large CSVs stay cleanly citable in RAG
    pages: list[ParsedPage] = []
    header_banner = f"CSV Columns: {', '.join(headers)}\n"
    for idx in range(0, len(formatted_rows), CSV_ROWS_PER_PAGE):
        batch = formatted_rows[idx : idx + CSV_ROWS_PER_PAGE]
        page_num = (idx // CSV_ROWS_PER_PAGE) + 1
        pages.append(
            ParsedPage(
                page_number=page_num,
                text=header_banner + "\n".join(batch),
            )
        )

    return pages, warnings


def _parse_plain_text(raw_bytes: bytes) -> tuple[list[ParsedPage], list[str]]:
    decoded = _normalize_text(raw_bytes.decode("utf-8-sig"))
    if not decoded:
        raise ValueError("Text file is empty after stripping whitespace.")
    return [ParsedPage(page_number=1, text=decoded)], []


def parse_document(filename: str, raw_bytes: bytes, doc_id: str = "") -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        if ext == ".pdf":
            pages, warnings = _parse_pdf(raw_bytes)
        elif ext == ".csv":
            pages, warnings = _parse_csv(raw_bytes)
        else:
            pages, warnings = _parse_plain_text(raw_bytes)
    except UnicodeDecodeError as exc:
        raise ValueError(f"File must be valid UTF-8 text: {exc}") from exc

    char_count = sum(len(p.text) for p in pages)
    return ParsedDocument(
        doc_id=doc_id,
        filename=filename,
        file_type=ext.lstrip("."),
        page_count=len(pages),
        char_count=char_count,
        warnings=warnings,
        pages=pages,
    )
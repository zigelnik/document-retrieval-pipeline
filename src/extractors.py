"""PDF and DOCX text extraction.

Only text-based PDFs are supported; OCR is out of scope. DOCX extraction reads
body paragraphs and tables in document order (headers, footers, images, and
embedded objects are not extracted).
"""

from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from src.exceptions import (
    DocumentExtractionError,
    NoExtractableTextError,
    SourceFileNotFoundError,
    UnsupportedFileTypeError,
)
from src.models import ExtractedDocument, TextSegment
from src.text_normalization import clean_text

SUPPORTED_EXTENSIONS: dict[str, str] = {".pdf": "pdf", ".docx": "docx"}
DOCX_TABLE_CELL_SEPARATOR = " | "

logger = logging.getLogger(__name__)


def validate_source_file(path: str | Path) -> Path:
    """Validate an input document path and return it resolved to an absolute path.

    The extension is checked first, so unsupported files are rejected without
    being opened.

    Raises:
        UnsupportedFileTypeError: If the extension is not .pdf or .docx.
        SourceFileNotFoundError: If the path does not exist or is not a file.
    """
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        shown = path.suffix or "(no extension)"
        raise UnsupportedFileTypeError(
            f"Unsupported file type {shown} for '{path.name}'. Supported types: {supported}."
        )
    if not path.is_file():
        raise SourceFileNotFoundError(f"File not found: {path}")
    return path.resolve()


def extract_document(path: str | Path) -> ExtractedDocument:
    """Validate ``path`` and extract cleaned text from the PDF or DOCX file.

    Raises:
        UnsupportedFileTypeError: If the extension is not supported.
        SourceFileNotFoundError: If the file does not exist.
        DocumentExtractionError: If the file is corrupt, encrypted, or unreadable.
        NoExtractableTextError: If the file contains no usable text.
    """
    resolved = validate_source_file(path)
    file_type = SUPPORTED_EXTENSIONS[resolved.suffix.lower()]
    if file_type == "pdf":
        segments = _extract_pdf_segments(resolved)
    else:
        segments = _extract_docx_segments(resolved)
    return ExtractedDocument(source_path=resolved, file_type=file_type, segments=segments)


# --- PDF -------------------------------------------------------------------


def _extract_pdf_segments(path: Path) -> tuple[TextSegment, ...]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentExtractionError(
                f"'{path.name}' is password-protected and cannot be read."
            )
        segments = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_text(_extract_pdf_page_text(page))
            if text:
                segments.append(TextSegment(text=text, page_number=page_number))
    except DocumentExtractionError:
        raise
    except Exception as exc:  # pypdf raises many exception types on corrupt input
        raise DocumentExtractionError(
            f"Could not read PDF '{path.name}': the file appears to be corrupt "
            f"or unreadable ({type(exc).__name__})."
        ) from exc

    if not segments:
        raise NoExtractableTextError(
            f"'{path.name}' contains no extractable text. It may be a scanned or "
            "image-only PDF; OCR is not supported."
        )
    return tuple(segments)


def _extract_pdf_page_text(page) -> str:
    """Extract one page's text, preferring layout mode.

    Layout mode keeps vertical gaps as blank lines, which preserves paragraph
    boundaries; plain mode joins every line with a single newline. Fall back to
    plain mode if layout extraction fails on an unusual page.
    """
    try:
        return page.extract_text(extraction_mode="layout")
    except Exception as exc:  # noqa: BLE001 - retry with the simpler extractor
        logger.debug("Layout extraction failed (%s); using plain mode.", type(exc).__name__)
        return page.extract_text()


# --- DOCX ------------------------------------------------------------------


def _extract_docx_segments(path: Path) -> tuple[TextSegment, ...]:
    try:
        document = Document(str(path))
        blocks = [_docx_block_text(item) for item in document.iter_inner_content()]
    except Exception as exc:  # python-docx/zipfile/lxml errors on corrupt input
        raise DocumentExtractionError(
            f"Could not read DOCX '{path.name}': the file appears to be corrupt "
            f"or unreadable ({type(exc).__name__})."
        ) from exc

    text = clean_text("\n\n".join(blocks))
    if not text:
        raise NoExtractableTextError(f"'{path.name}' contains no extractable text.")
    return (TextSegment(text=text, page_number=None),)


def _docx_block_text(item: Paragraph | Table) -> str:
    if isinstance(item, Table):
        return _docx_table_text(item)
    return item.text


def _docx_table_text(table: Table) -> str:
    """Render a table as one line per row with cells separated by ' | '.

    Merged cells are reported by python-docx once per grid position; each
    underlying cell is emitted only once. Nested tables are included.
    """
    # Holding the lxml elements themselves keeps their identity stable
    # (an id() of a garbage-collected proxy could be reused).
    seen: set[object] = set()
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            if cell._tc in seen:
                continue
            seen.add(cell._tc)
            parts = [_docx_block_text(inner) for inner in cell.iter_inner_content()]
            cell_text = " ".join(" ".join(parts).split())
            if cell_text:
                cells.append(cell_text)
        if cells:
            rows.append(DOCX_TABLE_CELL_SEPARATOR.join(cells))
    return "\n".join(rows)

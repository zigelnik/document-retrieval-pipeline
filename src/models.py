"""Typed data models for extracted documents and chunks."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

# Separator placed between segments (PDF pages) when building the full text.
# A blank line, so a page break is also a paragraph boundary.
SEGMENT_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class TextSegment:
    """A cleaned, non-empty block of extracted text.

    For PDFs, one segment per page that has text, with its 1-based page number.
    For DOCX, a single segment with ``page_number=None`` (pagination is
    layout-dependent and not available from python-docx).
    """

    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Text extracted from one source document.

    ``text`` is the concatenation of all segment texts joined by
    :data:`SEGMENT_SEPARATOR`; chunk character offsets refer to it.
    """

    source_path: Path
    file_type: str  # "pdf" or "docx"
    segments: tuple[TextSegment, ...]
    text: str = field(init=False)
    _segment_starts: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        starts: list[int] = []
        offset = 0
        for segment in self.segments:
            starts.append(offset)
            offset += len(segment.text) + len(SEGMENT_SEPARATOR)
        object.__setattr__(self, "text", SEGMENT_SEPARATOR.join(s.text for s in self.segments))
        object.__setattr__(self, "_segment_starts", tuple(starts))

    def page_number_at(self, offset: int) -> int | None:
        """Return the page number of the segment containing character ``offset``."""
        if not self.segments:
            return None
        index = max(bisect_right(self._segment_starts, offset) - 1, 0)
        return self.segments[index].page_number


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of an extracted document's text.

    ``text == document.text[start_char:end_char]``. ``page_number`` is the
    page where the chunk begins (PDF only; ``None`` for DOCX).
    """

    index: int
    text: str
    start_char: int
    end_char: int
    page_number: int | None

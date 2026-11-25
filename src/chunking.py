"""Text chunking strategies: ``overlap``, ``sentence``, and ``paragraph``.

All sizes are measured in characters (not tokens). Every strategy returns
``(start, end)`` spans into the input text, so each chunk is an exact,
contiguous slice of the source: chunks are non-empty, ordered, trimmed of
surrounding whitespace, and never longer than ``chunk_size``.

When a unit longer than ``chunk_size`` is split at word boundaries, a last
piece shorter than :data:`MIN_CHUNK_CHARS` is avoided by re-splitting the last
two pieces evenly. In :func:`chunk_document`, a chunk shorter than
:data:`MIN_PAGE_FRAGMENT_CHARS` that is a whole PDF page on its own (a stray
page number or "Page 1 of 2") is dropped, unless it is the document's only
chunk.

These functions are pure: no I/O and no global state.
"""

from __future__ import annotations

import re

from src.exceptions import ChunkingValidationError
from src.models import Chunk, ExtractedDocument

SPLIT_STRATEGIES: tuple[str, ...] = ("overlap", "sentence", "paragraph")
# The word-boundary fallback avoids a last piece shorter than this.
MIN_CHUNK_CHARS = 80
# A chunk shorter than this that is a whole PDF page on its own is dropped.
MIN_PAGE_FRAGMENT_CHARS = 50

Span = tuple[int, int]

# A blank line (optionally containing spaces/tabs) separates paragraphs.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")
# Terminal punctuation, optionally followed by closing quotes/brackets.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*")
_CLOSERS = "\"'”’)]"
_OPENERS = "\"'“‘(["
# Longest single-line unit treated as a heading when packing chunks.
_MAX_HEADING_CHARS = 100
# Single-letter dotted abbreviations such as "e.g", "i.e", "U.S", "a.m".
_DOTTED_ABBREVIATION = re.compile(r"(?:[^\W\d_]\.)+[^\W\d_]")
# Lower-cased words that are commonly followed by a period mid-sentence.
_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "cf",
        "al", "inc", "ltd", "co", "corp", "dept", "est", "approx", "no", "nos",
        "fig", "figs", "vol", "eq", "ref", "sec", "ch", "pp",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
        "nov", "dec",
    }
)


# --- Public API --------------------------------------------------------------


def validate_chunk_settings(strategy: str, chunk_size: int, overlap: int = 0) -> None:
    """Validate a strategy and its settings.

    Rules: ``chunk_size`` is a positive integer; ``overlap`` is a non-negative
    integer; for ``overlap`` the overlap must be smaller than ``chunk_size``;
    for ``sentence``/``paragraph`` overlap is not applicable and must be 0
    (it is rejected rather than silently ignored).

    Raises:
        ChunkingValidationError: With a message naming the valid choices/range.
    """
    if strategy not in SPLIT_STRATEGIES:
        raise ChunkingValidationError(
            f"Invalid chunking strategy {strategy!r}. "
            f"Valid choices: {', '.join(SPLIT_STRATEGIES)}."
        )
    if not _is_int(chunk_size) or chunk_size <= 0:
        raise ChunkingValidationError(
            f"chunk_size must be a positive integer number of characters (got {chunk_size!r})."
        )
    if not _is_int(overlap) or overlap < 0:
        raise ChunkingValidationError(
            f"overlap must be a non-negative integer number of characters (got {overlap!r})."
        )
    if strategy == "overlap" and overlap >= chunk_size:
        raise ChunkingValidationError(
            f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})."
        )
    if strategy != "overlap" and overlap != 0:
        raise ChunkingValidationError(
            f"overlap applies only to the 'overlap' strategy; "
            f"it cannot be used with '{strategy}'."
        )


def split_text(text: str, strategy: str, chunk_size: int, overlap: int = 0) -> list[Span]:
    """Split ``text`` with the given strategy and return chunk spans.

    Raises:
        ChunkingValidationError: If the strategy or settings are invalid.
    """
    validate_chunk_settings(strategy, chunk_size, overlap)
    if strategy == "overlap":
        return _window_spans(text, 0, len(text), chunk_size, overlap)
    if strategy == "sentence":
        return _pack_units(text, split_sentences(text), chunk_size)
    return _pack_units(text, _paragraph_units(text, chunk_size), chunk_size)


def chunk_document(
    document: ExtractedDocument, strategy: str, chunk_size: int, overlap: int = 0
) -> list[Chunk]:
    """Chunk an extracted document, attaching the starting page to each chunk.

    Short whole-page fragments are dropped (see the module docstring), so
    chunk indexes are renumbered to stay contiguous.

    Raises:
        ChunkingValidationError: If the strategy or settings are invalid.
    """
    text = document.text
    spans = split_text(text, strategy, chunk_size, overlap)
    kept = [span for span in spans if not _is_page_fragment(document, span)] or spans
    return [
        Chunk(
            index=index,
            text=text[start:end],
            start_char=start,
            end_char=end,
            page_number=document.page_number_at(start),
        )
        for index, (start, end) in enumerate(kept)
    ]


def split_paragraphs(text: str) -> list[Span]:
    """Return trimmed spans of paragraphs separated by blank lines.

    Single newlines (wrapped lines) do not end a paragraph.
    """
    spans: list[Span] = []
    position = 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        _append_trimmed(text, position, match.start(), spans)
        position = match.end()
    _append_trimmed(text, position, len(text), spans)
    return spans


def split_sentences(text: str) -> list[Span]:
    """Return trimmed sentence spans.

    Paragraph breaks always end a sentence. Within a paragraph, a sentence
    ends at ``.``, ``!``, ``?`` or ``…`` (plus closing quotes/brackets) that is
    followed by whitespace and a character that is not lower-case. Periods
    in decimals/URLs (no following whitespace), common abbreviations
    ("Dr.", "e.g."), single-letter initials, and numbered-list markers at
    the start of a line do not end a sentence.
    """
    spans: list[Span] = []
    for para_start, para_end in split_paragraphs(text):
        _append_sentences(text, para_start, para_end, spans)
    return spans


# --- Internals ---------------------------------------------------------------


def _append_sentences(text: str, para_start: int, para_end: int, spans: list[Span]) -> None:
    """Append the sentence spans of one paragraph ``text[para_start:para_end]``."""
    sentence_start = para_start
    for match in _SENTENCE_END.finditer(text, para_start, para_end):
        end = match.end()
        if end >= para_end:
            break
        if not text[end].isspace():
            continue
        next_char_index = _skip_ws(text, end, para_end)
        if next_char_index >= para_end:
            break
        if _is_sentence_boundary(text, para_start, match, next_char_index):
            _append_trimmed(text, sentence_start, end, spans)
            sentence_start = next_char_index
    _append_trimmed(text, sentence_start, para_end, spans)


def _paragraph_units(text: str, chunk_size: int) -> list[Span]:
    """Paragraphs, with any paragraph longer than ``chunk_size`` replaced by its sentences.

    This makes the oversized-paragraph fallback split at sentence boundaries
    first; only a sentence that is itself too long is split at word boundaries
    (in :func:`_pack_units`).
    """
    units: list[Span] = []
    for start, end in split_paragraphs(text):
        if end - start > chunk_size:
            _append_sentences(text, start, end, units)
        else:
            units.append((start, end))
    return units


def _balance_tail(text: str, spans: list[Span]) -> list[Span]:
    """Re-split the last two windows evenly if the last is shorter than :data:`MIN_CHUNK_CHARS`.

    Used on the word-boundary windows of one oversized unit, so its tail does
    not become a fragment like ``"good thing."``. The cut moves back to the
    nearest whitespace; without one the windows are left unchanged.
    """
    if len(spans) < 2 or spans[-1][1] - spans[-1][0] >= MIN_CHUNK_CHARS:
        return spans
    first_start, last_end = spans[-2][0], spans[-1][1]
    cut = _last_whitespace(text, first_start, first_start + (last_end - first_start) // 2)
    if not text[cut].isspace():
        return spans
    left_end = cut
    while text[left_end - 1].isspace():
        left_end -= 1
    return spans[:-2] + [(first_start, left_end), (_skip_ws(text, cut, last_end), last_end)]


def _is_page_fragment(document: ExtractedDocument, span: Span) -> bool:
    """True for a short chunk that is the entire text of one PDF page."""
    start, end = span
    if end - start >= MIN_PAGE_FRAGMENT_CHARS or document.page_number_at(start) is None:
        return False
    return document.segment_bounds_at(start) == span


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _skip_ws(text: str, index: int, stop: int) -> int:
    while index < stop and text[index].isspace():
        index += 1
    return index


def _append_trimmed(text: str, start: int, end: int, spans: list[Span]) -> None:
    start = _skip_ws(text, start, end)
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start, end))


def _is_sentence_boundary(
    text: str, para_start: int, match: re.Match[str], next_char_index: int
) -> bool:
    if text[next_char_index].islower():
        return False
    if match.group().rstrip(_CLOSERS) != ".":
        return True  # "!", "?", "...", "?!" etc.

    token_start = match.start()
    while token_start > para_start and not text[token_start - 1].isspace():
        token_start -= 1
    token = text[token_start : match.start()].lstrip(_OPENERS)
    if not token:
        return True
    if len(token) == 1 and token.isalpha() and token.isupper():
        return False  # initial: "J. Smith"
    if token.lower() in _ABBREVIATIONS or _DOTTED_ABBREVIATION.fullmatch(token):
        return False
    at_line_start = token_start == para_start or text[token_start - 1] == "\n"
    if at_line_start and token.isdigit() and len(token) <= 3:
        return False  # numbered list marker: "1. Install the client"
    return True


def _is_heading_like(text: str, span: Span) -> bool:
    """True for a short single-line unit without sentence-ending punctuation.

    Such a unit (a heading or a lead-in like "Steps:") introduces the text
    that follows it, so it should not be left dangling at the end of a chunk.
    """
    unit = text[span[0] : span[1]]
    if "\n" in unit or len(unit) > _MAX_HEADING_CHARS:
        return False
    return unit.rstrip(_CLOSERS)[-1:] not in {".", "!", "?", "…", ",", ";"}


def _pack_units(text: str, units: list[Span], chunk_size: int) -> list[Span]:
    """Greedily pack consecutive units into chunks of at most ``chunk_size``.

    When a chunk must be closed and its last unit is heading-like, that unit
    is carried over to start the next chunk, provided it fits there together
    with the next unit. A unit longer than ``chunk_size`` is emitted on its
    own, split at word boundaries (with a balanced tail, see
    :func:`_balance_tail`).
    """
    spans: list[Span] = []
    current: list[Span] = []

    def flush() -> None:
        if current:
            spans.append((current[0][0], current[-1][1]))
            current.clear()

    for start, end in units:
        if end - start > chunk_size:
            flush()
            spans.extend(_balance_tail(text, _window_spans(text, start, end, chunk_size, 0)))
        elif not current or end - current[0][0] <= chunk_size:
            current.append((start, end))
        else:
            carried: list[Span] = []
            if (
                len(current) > 1
                and _is_heading_like(text, current[-1])
                and end - current[-1][0] <= chunk_size
            ):
                carried.append(current.pop())
            flush()
            current.extend(carried)
            current.append((start, end))
    flush()
    return spans


def _window_spans(text: str, lo: int, hi: int, chunk_size: int, overlap: int) -> list[Span]:
    """Split ``text[lo:hi]`` into windows of at most ``chunk_size`` characters.

    Window ends move back to the last whitespace; a token with no whitespace
    within ``chunk_size`` is split hard. Each next window starts about
    ``overlap`` characters before the previous end, moved forward to the start
    of a word (so the actual overlap is at most ``overlap``). No non-whitespace
    character is ever skipped.
    """
    spans: list[Span] = []
    start = _skip_ws(text, lo, hi)
    while start < hi:
        limit = start + chunk_size
        end = hi if limit >= hi else _last_whitespace(text, start, limit)
        span_end = end
        while text[span_end - 1].isspace():
            span_end -= 1
        spans.append((start, span_end))
        if end >= hi:
            break

        raw_start = max(span_end - overlap, start + 1)
        # Do not start inside a word; never move past the previous chunk's end.
        next_start = raw_start
        while (
            next_start < span_end
            and not text[next_start].isspace()
            and not text[next_start - 1].isspace()
        ):
            next_start += 1
        if next_start >= span_end and not text[end].isspace():
            # Hard split inside one long token: keep the overlap mid-token.
            next_start = raw_start
        start = _skip_ws(text, next_start, hi)
    return spans


def _last_whitespace(text: str, start: int, limit: int) -> int:
    """Largest ``i`` in ``(start, limit]`` with ``text[i]`` whitespace, else ``limit``."""
    for index in range(limit, start, -1):
        if text[index].isspace():
            return index
    return limit

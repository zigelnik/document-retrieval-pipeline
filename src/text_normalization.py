"""Conservative cleaning of extracted document text.

:func:`clean_text` only fixes encoding/whitespace artifacts. It deliberately
does not remove headers, footers, numbers, or punctuation, because such
heuristics can delete meaningful content.

Two narrow, documented exceptions remove text that is an extraction artifact
rather than content:

- :func:`remove_toc_entries` drops table-of-contents entry lines (title, dot
  leader, page number). Such lines carry no answers but pack many section
  titles into a small chunk, so they outrank real content in semantic search.
- :func:`collapse_repeated_text` collapses a phrase that a PDF drew several
  times on top of itself (overlay/chart glitches), which extraction returns
  as copies glued together or stacked on consecutive lines.
"""

from __future__ import annotations

import re
import unicodedata

# Vertical separators that should become ordinary newlines.
_TO_NEWLINE = str.maketrans(
    {"\f": "\n", "\v": "\n", "\x85": "\n", " ": "\n", " ": "\n"}
)
# C0/C1 control characters except tab and newline, plus the byte-order mark.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f﻿]")
# Any run of whitespace other than newline (spaces, tabs, NBSP, ...).
_HORIZONTAL_WS = re.compile(r"[^\S\n]+")
_SPACES_AROUND_NEWLINE = re.compile(r" *\n *")
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
# A ToC entry, matched against a line with whitespace runs collapsed: title
# text, a leader (4+ dots, optionally single-spaced; 2+ ellipsis characters;
# or 4+ middle dots), then a page number ending the line: 1-4 digits or a
# front-matter roman numeral (i to xxxix; a wider character class would match
# words such as "did" or "mix"). The trailing page number keeps form blanks
# ("Name: ....") and prose ellipses intact.
_TOC_ENTRY = re.compile(
    r"\S.*?\s*(?:(?:\.\s?){4,}|…{2,}|(?:·\s?){4,})\s*"
    r"(?P<page>\d{1,4}|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3}))",
    re.IGNORECASE,
)
# The same leader in raw text, where layout extraction may space dots widely.
_RAW_LEADER = re.compile(r"(?:\.\s*){4,}|…{2,}|(?:·\s*){4,}")
# A wide horizontal gap inside a raw line's title, after at least
# _MIN_COLUMN_CHARS of text: layout extraction placed two columns on one line
# (body text beside a ToC), so the line is not a ToC entry and must be kept.
# A gap after a short label ("PART A", "Table 1", "1.") is a tab stop inside
# a genuine entry.
_WIDE_GAP = re.compile(r"(?<=\S)[ \t]{8,}(?=\S)")
_MIN_COLUMN_CHARS = 20
_TOC_HEADING = re.compile(r"(?:table of )?contents:?", re.IGNORECASE)
# Fewer candidate lines than this in one block are left alone: a lone
# "Total ...... 42" is more likely data than a ToC.
_MIN_TOC_ENTRIES = 3
# A phrase of 20-300 characters repeated 3+ times back to back, with the copies
# glued together or separated only by newlines. The phrase starts at a word
# start and ends in a word character or closing punctuation, so space-separated
# table cells ("Steel Steel Steel", "Polyester powder coat Polyester ...") can
# never match through a rotated phrase that hides the separating space.
_REPEATED_PHRASE = re.compile(
    r"(?<!\w)(\S.{18,298}?[\w.,:;!?)\]}”’\"'])(?:\n*\1){2,}"
)
# A repeated phrase must have this many distinct letters, which excludes
# runs of dots and short repeated table headers such as "Yrs Old".
_MIN_PHRASE_LETTERS = 8


def clean_text(text: str) -> str:
    """Return ``text`` cleaned for chunking.

    Steps: Unicode NFC; CRLF/CR and other vertical separators to LF; drop
    control characters (keeping tabs/newlines); collapse horizontal whitespace
    to one space; trim spaces at line ends; collapse 3+ newlines to a single
    blank line (preserving paragraph boundaries); strip the result.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_TO_NEWLINE)
    text = _CONTROL_CHARS.sub("", text)
    text = _HORIZONTAL_WS.sub(" ", text)
    text = _SPACES_AROUND_NEWLINE.sub("\n", text)
    text = _EXTRA_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def collapse_repeated_text(text: str) -> str:
    """Replace a phrase repeated 3+ times back to back with a single copy.

    Targets PDF overlay glitches, e.g. ``"previous surveyprevious survey
    previous survey..."`` or the same line stacked three times. Only copies
    that are glued together or separated by newlines are collapsed; copies
    separated by spaces on one line (identical table cells) are kept, as are
    a phrase that appears only twice and short or letter-poor phrases.
    Expects text that has already been through :func:`clean_text`.
    """

    def single_copy(match: re.Match[str]) -> str:
        phrase = match.group(1)
        letters = {char for char in phrase.lower() if char.isalpha()}
        return phrase if len(letters) >= _MIN_PHRASE_LETTERS else match.group()

    return _REPEATED_PHRASE.sub(single_copy, text)


def remove_toc_entries(text: str) -> str:
    """Return ``text`` without its table-of-contents entry lines.

    ``text`` is one block, judged as a whole: a PDF page or a DOCX body. A
    candidate line is a title, a dot leader, and a page number, e.g.
    ``"2. Background & Objectives .... 7"``. Candidates are removed only if
    the block looks like a ToC (see :func:`_looks_like_toc`); otherwise the
    text is returned unchanged. This keeps questionnaire answer codes and
    numbered price/data lists, which share the line shape, intact.

    Run it on raw extracted text, before :func:`clean_text`: a line whose
    title holds a wide horizontal gap is two layout columns side by side
    (body text next to a ToC) and is kept, and that gap is only visible
    before whitespace is collapsed. Already-cleaned text works too.

    When entries are removed, a line reading exactly ``Contents`` or
    ``Table of Contents`` is removed too, blank-line runs left behind are
    collapsed, and the result is stripped.
    """
    lines = text.split("\n")
    page_refs = [_entry_page_ref(line) for line in lines]
    if not _looks_like_toc([ref for ref in page_refs if ref is not None]):
        return text
    kept = [
        line
        for line, ref in zip(lines, page_refs)
        if ref is None and not _TOC_HEADING.fullmatch(" ".join(line.split()))
    ]
    return _EXTRA_BLANK_LINES.sub("\n\n", "\n".join(kept)).strip()


def _entry_page_ref(line: str) -> str | None:
    """Return the page reference if ``line`` is a ToC entry, else ``None``."""
    match = _TOC_ENTRY.fullmatch(" ".join(line.split()))
    if match is None:
        return None
    leader = _RAW_LEADER.search(line)
    title = (line[: leader.start()] if leader else line).strip()
    if any(gap.start() >= _MIN_COLUMN_CHARS for gap in _WIDE_GAP.finditer(title)):
        return None
    return match["page"]


def _looks_like_toc(page_refs: list[str]) -> bool:
    """True if a block's candidate page references read like a ToC.

    A ToC has at least :data:`_MIN_TOC_ENTRIES` entries and its arabic page
    numbers never decrease (roman front-matter numbers are ignored for the
    ordering). Answer codes in questionnaires restart at 1 for each question
    (``1 2 3 1 2 3``) or, for a single question, run exactly ``1 2 3 ... k``;
    both are rejected.
    """
    if len(page_refs) < _MIN_TOC_ENTRIES:
        return False
    numbers = [int(ref) for ref in page_refs if ref.isdigit()]
    if any(later < earlier for earlier, later in zip(numbers, numbers[1:])):
        return False
    return not (numbers and numbers == list(range(1, len(numbers) + 1)))

"""Conservative cleaning of extracted document text.

Cleaning only fixes encoding/whitespace artifacts. It deliberately does not
remove headers, footers, numbers, or punctuation, because such heuristics can
delete meaningful content.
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

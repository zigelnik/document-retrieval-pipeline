"""Exact duplicate detection: raw-file hash and normalized-content hash.

Two deterministic hashes identify duplicates (docs/PROJECT_SPEC.md section 8):

- ``file_hash``: SHA-256 of the original file bytes (byte-identical files).
- ``content_hash``: SHA-256 of the extracted text after normalization (equal
  text despite whitespace/newline differences or a different container format).

No similarity-based (near-duplicate) detection is performed.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from src.exceptions import DocumentExtractionError

_HASH_BLOCK_BYTES = 1024 * 1024
_WHITESPACE_RUN = re.compile(r"\s+")


def compute_file_hash(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes.

    Raises:
        DocumentExtractionError: If the file cannot be read.
    """
    path = Path(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(_HASH_BLOCK_BYTES), b""):
                digest.update(block)
    except OSError as exc:
        raise DocumentExtractionError(
            f"Could not read '{path.name}' ({type(exc).__name__})."
        ) from exc
    return digest.hexdigest()


def normalize_for_content_hash(text: str) -> str:
    """Normalize extracted text for the content hash.

    Unicode NFC, CRLF/CR to LF, every whitespace run collapsed to one space,
    and leading/trailing whitespace stripped. Case and punctuation are kept so
    that meaningfully different technical text is not treated as equal.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WHITESPACE_RUN.sub(" ", text).strip()


def compute_content_hash(text: str) -> str:
    """Return the SHA-256 hex digest of :func:`normalize_for_content_hash` of ``text``."""
    return hashlib.sha256(normalize_for_content_hash(text).encode("utf-8")).hexdigest()

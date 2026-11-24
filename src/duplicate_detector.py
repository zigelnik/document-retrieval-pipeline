"""Exact duplicate detection: raw-file hash, normalized-content hash, and source path.

Two deterministic hashes identify duplicates (docs/PROJECT_SPEC.md section 8):

- ``file_hash``: SHA-256 of the original file bytes (byte-identical files).
- ``content_hash``: SHA-256 of the extracted text after normalization (equal
  text despite whitespace/newline differences or a different container format).

A stored document at the same canonical ``source_path`` is also a candidate:
it means the location is being reindexed. No similarity-based (near-duplicate)
detection is performed, and nothing here modifies stored data.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from uuid import UUID

from src.exceptions import DocumentExtractionError, DuplicateDocumentError
from src.models import StoredDocument

_HASH_BLOCK_BYTES = 1024 * 1024
_WHITESPACE_RUN = re.compile(r"\s+")


class MatchReason(str, Enum):
    """Why a stored document is a duplicate candidate."""

    SOURCE_PATH = "same source path"
    FILE_HASH = "identical file bytes"
    CONTENT_HASH = "identical extracted text"


@dataclass(frozen=True)
class DuplicateCandidate:
    """A stored document that matches the incoming file, with the reasons."""

    document: StoredDocument
    reasons: tuple[MatchReason, ...]

    @property
    def is_same_source(self) -> bool:
        """True when the stored document has the incoming file's source path."""
        return MatchReason.SOURCE_PATH in self.reasons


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


def classify_candidates(
    documents: Iterable[StoredDocument],
    *,
    source_path: str,
    file_hash: str,
    content_hash: str,
) -> list[DuplicateCandidate]:
    """Attach match reasons to stored documents; drop those that do not match.

    Same-source candidates come first; otherwise the input order is kept.
    """
    candidates: list[DuplicateCandidate] = []
    for document in documents:
        reasons = tuple(
            reason
            for reason, matched in (
                (MatchReason.SOURCE_PATH, document.source_path == source_path),
                (MatchReason.FILE_HASH, document.file_hash == file_hash),
                (MatchReason.CONTENT_HASH, document.content_hash == content_hash),
            )
            if matched
        )
        if reasons:
            candidates.append(DuplicateCandidate(document, reasons))
    candidates.sort(key=lambda candidate: not candidate.is_same_source)
    return candidates


def select_replacement_target(
    candidates: Sequence[DuplicateCandidate], requested_id: UUID | None = None
) -> DuplicateCandidate:
    """Choose which stored document a ``replace`` decision applies to. Never guesses.

    Rules:

    - If a candidate has the same source path, it is the only valid target:
      a source path has exactly one indexed representation.
    - Otherwise, ``requested_id`` must name one of the candidates.
    - Without ``requested_id``, a single candidate is the target; with more
      than one, the choice is ambiguous and an error is raised.

    Raises:
        DuplicateDocumentError: If there are no candidates, the requested ID is
            not a valid target, or the target is ambiguous.
    """
    if not candidates:
        raise DuplicateDocumentError("There is no existing document to replace.")

    same_source = next((c for c in candidates if c.is_same_source), None)
    if same_source is not None:
        if requested_id is not None and requested_id != same_source.document.id:
            raise DuplicateDocumentError(
                f"This file's path is already indexed as document {same_source.document.id}; "
                f"only that document can be replaced by this file."
            )
        return same_source

    if requested_id is not None:
        for candidate in candidates:
            if candidate.document.id == requested_id:
                return candidate
        raise DuplicateDocumentError(
            f"Document {requested_id} is not one of the duplicate candidates: "
            f"{_id_list(candidates)}."
        )

    if len(candidates) == 1:
        return candidates[0]
    raise DuplicateDocumentError(
        f"{len(candidates)} existing documents match this file ({_id_list(candidates)}). "
        f"Choose the one to replace with --replace-id."
    )


def _id_list(candidates: Sequence[DuplicateCandidate]) -> str:
    return ", ".join(str(candidate.document.id) for candidate in candidates)

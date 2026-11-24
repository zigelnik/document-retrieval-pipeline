"""Semantic search over all indexed chunks.

Validation of search requests: the query text, the number of results
(top-k), and the optional filename filter. Validators raise
:class:`SearchValidationError` with a message that is safe to show the user.
"""

from __future__ import annotations

from src.config import MAX_TOP_K
from src.exceptions import SearchValidationError


def validate_query(query: object) -> str:
    """Return the query without surrounding whitespace.

    Raises:
        SearchValidationError: If the query is not text or is empty/whitespace.
    """
    if not isinstance(query, str):
        raise SearchValidationError(f"The search query must be text (got {type(query).__name__}).")
    stripped = query.strip()
    if not stripped:
        raise SearchValidationError("The search query is empty. Provide some text to search for.")
    return stripped


def validate_top_k(top_k: object) -> int:
    """Return ``top_k`` if it is an integer from 1 to ``MAX_TOP_K``.

    Raises:
        SearchValidationError: Otherwise.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        raise SearchValidationError(
            f"top-k must be an integer from 1 to {MAX_TOP_K} (got {top_k!r})."
        )
    return top_k


def validate_filename(filename: object) -> str | None:
    """Return the filename filter without surrounding whitespace, or ``None``.

    Raises:
        SearchValidationError: If a filter is given but is not text or is empty.
    """
    if filename is None:
        return None
    if not isinstance(filename, str) or not filename.strip():
        raise SearchValidationError(
            "The filename filter is empty. Give a stored filename such as 'guide.pdf', "
            "or omit the filter to search all documents."
        )
    return filename.strip()

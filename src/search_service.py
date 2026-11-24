"""Semantic search over all indexed chunks.

The service validates the request, embeds the query, and asks the store for
the nearest chunks; the CLI only parses arguments and renders the response.

Order of operations:

1. Validate the query, top-k, and optional filename filter (no I/O).
2. Count the chunks in scope (read-only). If there are none, return an empty
   response without sending the query to Gemini.
3. Embed the query with ``RETRIEVAL_QUERY`` using the same model and
   dimensions as the indexed chunks, and validate the vector.
4. Run an exact cosine-distance nearest-neighbor query in PostgreSQL/pgvector.

Data flow: the query text is sent to Google's Gemini API to generate its
embedding. No similarity threshold is applied: results are the nearest chunks,
not a guarantee of relevance.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from src.config import DEFAULT_TOP_K, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, MAX_TOP_K
from src.exceptions import ConfigurationError, EmbeddingError, SearchValidationError
from src.models import SearchResult, SearchScope


class ChunkSearchStore(Protocol):
    """Read operations the service needs (see ``PostgresDocumentRepository``)."""

    def count_searchable_chunks(
        self, embedding_model: str, filename: str | None = None
    ) -> SearchScope: ...

    def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        embedding_model: str,
        filename: str | None = None,
    ) -> list[SearchResult]: ...


class QueryEmbedder(Protocol):
    """Query embedding operation the service needs (see ``GeminiEmbedder``)."""

    model: str
    dimensions: int

    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class SearchResponse:
    """The outcome of one search, for display by the CLI.

    ``scope`` describes what was searched. ``results`` is empty only when
    nothing is in scope (no indexed chunks, or none with the filename).
    """

    query: str
    top_k: int
    filename: str | None
    scope: SearchScope
    results: tuple[SearchResult, ...]
    elapsed_seconds: float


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


class SearchService:
    """Embed a query and return the most similar indexed chunks."""

    def __init__(
        self,
        store: ChunkSearchStore,
        embedder: QueryEmbedder,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Create the service.

        Raises:
            ConfigurationError: If the embedder's model or dimensions differ from
                the configured ones used for indexed chunks.
        """
        if embedder.model != EMBEDDING_MODEL or embedder.dimensions != EMBEDDING_DIMENSIONS:
            raise ConfigurationError(
                f"The embedder must use {EMBEDDING_MODEL} with {EMBEDDING_DIMENSIONS} "
                f"dimensions (got {embedder.model} with {embedder.dimensions})."
            )
        self._store = store
        self._embedder = embedder
        self._clock = clock

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, *, filename: str | None = None
    ) -> SearchResponse:
        """Return up to ``top_k`` chunks ranked by cosine similarity to ``query``.

        Args:
            query: Search text; surrounding whitespace is removed.
            top_k: Maximum number of results, 1-100 (default 5).
            filename: Optional stored filename to restrict the search to
                (case-insensitive exact match).

        Raises:
            SearchValidationError: Invalid query, top-k, or filename.
            EmbeddingError: The query could not be embedded or its vector is invalid.
            DatabaseConnectionError, DatabaseOperationError: A database failure.
        """
        started = self._clock()
        query = validate_query(query)
        top_k = validate_top_k(top_k)
        filename = validate_filename(filename)
        model = self._embedder.model

        scope = self._store.count_searchable_chunks(model, filename)
        if scope.chunk_count == 0:
            return SearchResponse(query, top_k, filename, scope, (), self._clock() - started)

        vector = self._embedder.embed_query(query)
        _validate_query_vector(vector, self._embedder.dimensions)
        results = self._store.search_chunks(
            vector, top_k, embedding_model=model, filename=filename
        )
        return SearchResponse(
            query, top_k, filename, scope, tuple(results), self._clock() - started
        )


def _validate_query_vector(vector: Sequence[float], dimensions: int) -> None:
    """Guard the SQL query: one finite vector of the indexed chunks' size.

    Raises:
        EmbeddingError: On a dimension or value mismatch.
    """
    if len(vector) != dimensions or not all(
        isinstance(value, (int, float)) and math.isfinite(value) for value in vector
    ):
        raise EmbeddingError(
            f"The query embedding is invalid (expected {dimensions} finite values); "
            "nothing was searched."
        )

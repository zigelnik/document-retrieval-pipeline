"""Test doubles for the indexing service: no network and no database."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.models import NewChunk, NewDocument, SearchResult, SearchScope, StoredDocument


def fake_vector(text: str) -> list[float]:
    """A deterministic, non-zero, finite 768-dimensional vector for ``text``."""
    seed = sum(text.encode("utf-8")) % 997
    return [((seed + i) % 13 + 1) / 13.0 for i in range(EMBEDDING_DIMENSIONS)]


class FakeEmbedder:
    """Records embedding calls; never touches the network."""

    model = EMBEDDING_MODEL
    dimensions = EMBEDDING_DIMENSIONS

    def __init__(
        self,
        *,
        error: Exception | None = None,
        transform: Callable[[list[list[float]]], list[list[float]]] | None = None,
        query_vector: list[float] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self._error = error
        self._transform = transform
        self._query_vector = query_vector

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._error is not None:
            raise self._error
        vectors = [fake_vector(text) for text in texts]
        return self._transform(vectors) if self._transform else vectors

    def embed_query(self, text: str) -> list[float]:
        """Return ``query_vector`` if given, else a deterministic vector for ``text``."""
        self.query_calls.append(text)
        if self._error is not None:
            raise self._error
        return list(self._query_vector) if self._query_vector is not None else fake_vector(text)


def make_stored(**overrides: Any) -> StoredDocument:
    """A :class:`StoredDocument` with harmless defaults."""
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    values: dict[str, Any] = {
        "id": uuid4(),
        "filename": "existing.pdf",
        "source_path": "/elsewhere/existing.pdf",
        "file_hash": "f" * 64,
        "content_hash": "c" * 64,
        "file_size_bytes": 100,
        "split_strategy": "paragraph",
        "chunk_size": 1000,
        "overlap": 0,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "created_at": now,
        "updated_at": now,
        "chunk_count": 3,
    }
    values.update(overrides)
    return StoredDocument(**values)


class FakeStore:
    """In-memory document store that records writes."""

    def __init__(self, documents: Sequence[StoredDocument] = (), *, error: Exception | None = None):
        self.documents = list(documents)
        self.lookups: list[tuple[str, str, str]] = []
        self.inserted: list[tuple[NewDocument, list[NewChunk]]] = []
        self.replaced: list[tuple[UUID, NewDocument, list[NewChunk]]] = []
        self._error = error

    @property
    def writes(self) -> int:
        return len(self.inserted) + len(self.replaced)

    def find_duplicate_candidates(
        self, source_path: str, file_hash: str, content_hash: str
    ) -> list[StoredDocument]:
        self.lookups.append((source_path, file_hash, content_hash))
        return [
            d
            for d in self.documents
            if d.source_path == source_path
            or d.file_hash == file_hash
            or d.content_hash == content_hash
        ]

    def insert_document(self, document: NewDocument, chunks: Sequence[NewChunk]) -> None:
        if self._error is not None:
            raise self._error
        self.inserted.append((document, list(chunks)))

    def replace_document(
        self, document_id: UUID, document: NewDocument, chunks: Sequence[NewChunk]
    ) -> None:
        if self._error is not None:
            raise self._error
        self.replaced.append((document_id, document, list(chunks)))


class FakeCatalog:
    """In-memory document catalog for the document manager; records deletions."""

    def __init__(self, documents: Sequence[StoredDocument] = (), *, error: Exception | None = None):
        self.documents = list(documents)
        self.deleted: list[UUID] = []
        self._error = error

    def list_documents(self) -> list[StoredDocument]:
        if self._error is not None:
            raise self._error
        return sorted(self.documents, key=lambda d: (d.filename.lower(), d.source_path))

    def get_document(self, document_id: UUID) -> StoredDocument | None:
        if self._error is not None:
            raise self._error
        return next((d for d in self.documents if d.id == document_id), None)

    def delete_document(self, document_id: UUID) -> StoredDocument | None:
        if self._error is not None:
            raise self._error
        document = self.get_document(document_id)
        if document is not None:
            self.documents.remove(document)
            self.deleted.append(document_id)
        return document


def make_search_result(**overrides: Any) -> SearchResult:
    """A :class:`SearchResult` with harmless defaults."""
    values: dict[str, Any] = {
        "chunk_id": 1,
        "document_id": uuid4(),
        "filename": "guide.pdf",
        "source_path": "/docs/guide.pdf",
        "chunk_index": 0,
        "split_strategy": "paragraph",
        "page_number": 1,
        "chunk_text": "Reset your password from the login page.",
        "cosine_similarity": 0.75,
    }
    values.update(overrides)
    return SearchResult(**values)


class FakeSearchStore:
    """In-memory search store that returns canned results and records calls."""

    def __init__(
        self,
        results: Sequence[SearchResult] = (),
        *,
        scope: SearchScope | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = list(results)
        self.scope = scope or SearchScope(
            chunk_count=len(self.results),
            document_count=len({r.document_id for r in self.results}),
        )
        self.count_calls: list[tuple[str, str | None]] = []
        self.search_calls: list[dict[str, Any]] = []
        self._error = error

    def count_searchable_chunks(
        self, embedding_model: str, filename: str | None = None
    ) -> SearchScope:
        self.count_calls.append((embedding_model, filename))
        if self._error is not None:
            raise self._error
        return self.scope

    def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        embedding_model: str,
        filename: str | None = None,
    ) -> list[SearchResult]:
        self.search_calls.append(
            {
                "query_embedding": list(query_embedding),
                "top_k": top_k,
                "embedding_model": embedding_model,
                "filename": filename,
            }
        )
        return self.results[:top_k]

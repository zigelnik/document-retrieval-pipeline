"""Single-document indexing: extract, chunk, check duplicates, embed, and store.

The service is the only place that orchestrates the pipeline; the CLI only
parses arguments, renders output, and asks the user questions through the
``resolver`` callback.

Order of operations (docs/PROJECT_SPEC.md section 9, "Transaction behavior"):

1. Extract, clean, hash, and chunk the file locally (no network or writes).
2. Look up duplicate candidates (read-only) and decide: skip, replace, or
   cancel. Skip/cancel return before anything is sent to Gemini.
3. Generate and validate *all* embeddings. A failure here changes nothing.
4. Insert or replace the document and all chunks in one transaction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from src.chunking import chunk_document, validate_chunk_settings
from src.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
)
from src.duplicate_detector import (
    DuplicateCandidate,
    classify_candidates,
    compute_content_hash,
    compute_file_hash,
    select_replacement_target,
)
from src.exceptions import (
    ConfigurationError,
    DuplicateDocumentError,
    EmbeddingError,
    NoExtractableTextError,
)
from src.extractors import extract_document
from src.models import Chunk, NewChunk, NewDocument, StoredDocument


class DuplicatePolicy(str, Enum):
    """What to do when the file matches an already indexed document."""

    ASK = "ask"
    SKIP = "skip"
    REPLACE = "replace"
    CANCEL = "cancel"


class DuplicateAction(str, Enum):
    """A concrete decision for one duplicate situation."""

    SKIP = "skip"
    REPLACE = "replace"
    CANCEL = "cancel"


class IndexingStatus(str, Enum):
    """Outcome of :meth:`IndexingService.index_file`."""

    INDEXED = "indexed"
    REPLACED = "replaced"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class DuplicateDecision:
    """The user's (or policy's) decision. ``target_id`` selects a replace target."""

    action: DuplicateAction
    target_id: UUID | None = None


@dataclass(frozen=True)
class ChunkSettings:
    """A validated chunking strategy and its character-based settings."""

    strategy: str
    chunk_size: int
    overlap: int


@dataclass(frozen=True)
class PreparedDocument:
    """A document extracted, hashed, and chunked locally, ready for embedding."""

    source_path: Path
    filename: str
    file_type: str
    file_hash: str
    content_hash: str
    file_size_bytes: int
    settings: ChunkSettings
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class IndexingResult:
    """Summary of one indexing run, for display by the CLI."""

    status: IndexingStatus
    filename: str
    source_path: Path
    settings: ChunkSettings
    chunk_count: int
    embedding_count: int
    elapsed_seconds: float
    document_id: UUID | None = None
    replaced: StoredDocument | None = None
    candidates: tuple[DuplicateCandidate, ...] = ()


class DocumentStore(Protocol):
    """Persistence operations the service needs (see ``PostgresDocumentRepository``)."""

    def find_duplicate_candidates(
        self, source_path: str, file_hash: str, content_hash: str
    ) -> list[StoredDocument]: ...

    def insert_document(self, document: NewDocument, chunks: Sequence[NewChunk]) -> None: ...

    def replace_document(
        self, document_id: UUID, document: NewDocument, chunks: Sequence[NewChunk]
    ) -> None: ...


class DocumentEmbedder(Protocol):
    """Embedding operations the service needs (see ``GeminiEmbedder``)."""

    model: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


DuplicateResolver = Callable[[PreparedDocument, Sequence[DuplicateCandidate]], DuplicateDecision]
"""Asks the user what to do about duplicates. Must return a decision."""

ProgressCallback = Callable[[str], None]


def resolve_chunk_settings(
    strategy: str, chunk_size: int | None = None, overlap: int | None = None
) -> ChunkSettings:
    """Apply defaults and validate chunk settings.

    ``chunk_size`` defaults to 1000. ``overlap`` defaults to 200 for the
    ``overlap`` strategy and to 0 otherwise; an explicit non-zero overlap for
    ``sentence``/``paragraph`` is rejected rather than ignored.

    Raises:
        ChunkingValidationError: If the strategy or settings are invalid.
    """
    size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
    if overlap is None:
        overlap = DEFAULT_OVERLAP if strategy == "overlap" else 0
    validate_chunk_settings(strategy, size, overlap)
    return ChunkSettings(strategy=strategy, chunk_size=size, overlap=overlap)


class IndexingService:
    """Index one PDF/DOCX file into the document store."""

    def __init__(
        self,
        store: DocumentStore,
        embedder: DocumentEmbedder,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Create the service.

        Raises:
            ConfigurationError: If the embedder's model or dimensions differ from
                the configured ones (search must use the same model and size).
        """
        if embedder.model != EMBEDDING_MODEL or embedder.dimensions != EMBEDDING_DIMENSIONS:
            raise ConfigurationError(
                f"The embedder must use {EMBEDDING_MODEL} with {EMBEDDING_DIMENSIONS} "
                f"dimensions (got {embedder.model} with {embedder.dimensions})."
            )
        self._store = store
        self._embedder = embedder
        self._clock = clock

    def prepare(self, path: str | Path, settings: ChunkSettings) -> PreparedDocument:
        """Extract, hash, and chunk a file. No network request or database write.

        Raises:
            UnsupportedFileTypeError, SourceFileNotFoundError: Invalid input path.
            DocumentExtractionError: Corrupt or unreadable file.
            NoExtractableTextError: No usable text.
            ChunkingValidationError: Invalid chunk settings.
        """
        validate_chunk_settings(settings.strategy, settings.chunk_size, settings.overlap)
        extracted = extract_document(path)
        source = extracted.source_path
        chunks = tuple(
            chunk_document(extracted, settings.strategy, settings.chunk_size, settings.overlap)
        )
        if not chunks:
            raise NoExtractableTextError(f"'{source.name}' produced no text chunks.")
        return PreparedDocument(
            source_path=source,
            filename=source.name,
            file_type=extracted.file_type,
            file_hash=compute_file_hash(source),
            content_hash=compute_content_hash(extracted.text),
            file_size_bytes=source.stat().st_size,
            settings=settings,
            chunks=chunks,
        )

    def index_file(
        self,
        path: str | Path,
        settings: ChunkSettings,
        *,
        on_duplicate: DuplicatePolicy = DuplicatePolicy.ASK,
        replace_id: UUID | None = None,
        resolver: DuplicateResolver | None = None,
        progress: ProgressCallback | None = None,
    ) -> IndexingResult:
        """Index one file, applying the duplicate policy when it is already indexed.

        Args:
            path: The PDF or DOCX file.
            settings: Validated chunk settings (see :func:`resolve_chunk_settings`).
            on_duplicate: Policy when stored documents match the file.
            replace_id: With ``REPLACE``, the stored document to replace when
                the target would otherwise be ambiguous.
            resolver: Interactive decision callback, required for ``ASK`` when
                a duplicate is found. ``None`` means no interactive terminal.
            progress: Optional callback receiving short stage descriptions.

        Raises:
            DocumentPipelineError: Any expected failure (invalid input,
                extraction, duplicate resolution, embedding, or database).
                Nothing is stored or changed when an error is raised.
        """
        notify = progress or (lambda message: None)
        started = self._clock()
        on_duplicate = DuplicatePolicy(on_duplicate)
        if replace_id is not None and on_duplicate is not DuplicatePolicy.REPLACE:
            raise DuplicateDocumentError("A replacement document ID requires the 'replace' policy.")

        notify(f"Extracting text from {Path(path).name}")
        prepared = self.prepare(path, settings)

        candidates = tuple(
            classify_candidates(
                self._store.find_duplicate_candidates(
                    str(prepared.source_path), prepared.file_hash, prepared.content_hash
                ),
                source_path=str(prepared.source_path),
                file_hash=prepared.file_hash,
                content_hash=prepared.content_hash,
            )
        )

        target: DuplicateCandidate | None = None
        if candidates:
            decision = self._decide(prepared, candidates, on_duplicate, replace_id, resolver)
            if decision.action is not DuplicateAction.REPLACE:
                status = (
                    IndexingStatus.SKIPPED
                    if decision.action is DuplicateAction.SKIP
                    else IndexingStatus.CANCELLED
                )
                return self._result(prepared, status, started, candidates=candidates)
            target = select_replacement_target(candidates, decision.target_id)
        elif replace_id is not None:
            raise DuplicateDocumentError(
                f"Document {replace_id} does not match '{prepared.filename}' by source path "
                f"or content; nothing was replaced."
            )

        texts = [chunk.text for chunk in prepared.chunks]
        noun = "chunk" if len(texts) == 1 else "chunks"
        notify(f"Generating embeddings for {len(texts)} {noun} with {self._embedder.model}")
        embeddings = self._embedder.embed_documents(texts)
        _validate_embeddings(embeddings, len(texts), self._embedder.dimensions)

        document_id = target.document.id if target else uuid4()
        document = self._new_document(prepared, document_id)
        chunks = [
            NewChunk(
                chunk_index=chunk.index,
                text=chunk.text,
                embedding=embedding,
                page_number=chunk.page_number,
                metadata={"start_char": chunk.start_char, "end_char": chunk.end_char},
            )
            for chunk, embedding in zip(prepared.chunks, embeddings)
        ]

        notify("Saving to database")
        if target is None:
            self._store.insert_document(document, chunks)
            status = IndexingStatus.INDEXED
        else:
            self._store.replace_document(document_id, document, chunks)
            status = IndexingStatus.REPLACED

        return self._result(
            prepared,
            status,
            started,
            document_id=document_id,
            embedding_count=len(embeddings),
            replaced=target.document if target else None,
            candidates=candidates,
        )

    # --- Internals -----------------------------------------------------------

    @staticmethod
    def _decide(
        prepared: PreparedDocument,
        candidates: Sequence[DuplicateCandidate],
        policy: DuplicatePolicy,
        replace_id: UUID | None,
        resolver: DuplicateResolver | None,
    ) -> DuplicateDecision:
        if policy is DuplicatePolicy.SKIP:
            return DuplicateDecision(DuplicateAction.SKIP)
        if policy is DuplicatePolicy.CANCEL:
            return DuplicateDecision(DuplicateAction.CANCEL)
        if policy is DuplicatePolicy.REPLACE:
            return DuplicateDecision(DuplicateAction.REPLACE, replace_id)
        if resolver is None:
            raise DuplicateDocumentError(
                f"'{prepared.filename}' matches {len(candidates)} indexed document(s) and "
                f"--on-duplicate is 'ask', but there is no interactive terminal to ask in. "
                f"Re-run with --on-duplicate skip, replace, or cancel."
            )
        return resolver(prepared, candidates)

    def _new_document(self, prepared: PreparedDocument, document_id: UUID) -> NewDocument:
        return NewDocument(
            id=document_id,
            filename=prepared.filename,
            source_path=str(prepared.source_path),
            file_hash=prepared.file_hash,
            content_hash=prepared.content_hash,
            file_size_bytes=prepared.file_size_bytes,
            split_strategy=prepared.settings.strategy,
            chunk_size=prepared.settings.chunk_size,
            overlap=prepared.settings.overlap,
            embedding_model=self._embedder.model,
            embedding_dimensions=self._embedder.dimensions,
        )

    def _result(
        self,
        prepared: PreparedDocument,
        status: IndexingStatus,
        started: float,
        *,
        document_id: UUID | None = None,
        embedding_count: int = 0,
        replaced: StoredDocument | None = None,
        candidates: tuple[DuplicateCandidate, ...] = (),
    ) -> IndexingResult:
        return IndexingResult(
            status=status,
            filename=prepared.filename,
            source_path=prepared.source_path,
            settings=prepared.settings,
            chunk_count=len(prepared.chunks),
            embedding_count=embedding_count,
            elapsed_seconds=self._clock() - started,
            document_id=document_id,
            replaced=replaced,
            candidates=candidates,
        )


def _validate_embeddings(
    embeddings: Sequence[Sequence[float]], expected_count: int, dimensions: int
) -> None:
    """Guard the database invariant: one finite vector of the right size per chunk.

    Raises:
        EmbeddingError: On a count, dimension, or value mismatch.
    """
    if len(embeddings) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embeddings but received {len(embeddings)}; "
            "nothing was stored."
        )
    for index, vector in enumerate(embeddings):
        if len(vector) != dimensions or not all(math.isfinite(value) for value in vector):
            raise EmbeddingError(
                f"Embedding for chunk {index} is invalid (expected {dimensions} finite "
                "values); nothing was stored."
            )

"""Tests for the single-file indexing service.

Unit tests use a fake store and a fake embedder: no network, no database.
Tests marked ``integration`` use the real PostgreSQL repository (Docker
Compose database) with the fake embedder; they skip when it is unavailable.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest

from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.database import PostgresDocumentRepository
from src.duplicate_detector import MatchReason, compute_content_hash
from src.exceptions import (
    ChunkingValidationError,
    ConfigurationError,
    DatabaseOperationError,
    DuplicateDocumentError,
    EmbeddingError,
    SourceFileNotFoundError,
    UnsupportedFileTypeError,
)
from src.indexing_service import (
    ChunkSettings,
    DuplicateAction,
    DuplicateDecision,
    DuplicatePolicy,
    IndexingService,
    IndexingStatus,
    resolve_chunk_settings,
)
from tests.fakes import FakeEmbedder, FakeStore, fake_vector, make_stored

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES / "sample.pdf"
SAMPLE_DOCX = FIXTURES / "sample.docx"
PARAGRAPH = ChunkSettings("paragraph", 1000, 0)


def make_service(
    store: FakeStore | None = None, embedder: FakeEmbedder | None = None
) -> tuple[IndexingService, FakeStore, FakeEmbedder]:
    store = store if store is not None else FakeStore()
    embedder = embedder if embedder is not None else FakeEmbedder()
    ticks = itertools.count(start=10.0, step=0.5)
    return IndexingService(store, embedder, clock=lambda: next(ticks)), store, embedder


def same_path_doc(path: Path, **overrides):
    return make_stored(source_path=str(path.resolve()), filename=path.name, **overrides)


# --- Chunk settings ------------------------------------------------------------


def test_settings_defaults_for_overlap_strategy() -> None:
    assert resolve_chunk_settings("overlap") == ChunkSettings("overlap", 1000, 200)


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_overlap_defaults_to_zero_for_structural_strategies(strategy: str) -> None:
    assert resolve_chunk_settings(strategy, 500) == ChunkSettings(strategy, 500, 0)


def test_explicit_overlap_rejected_for_structural_strategy() -> None:
    with pytest.raises(ChunkingValidationError, match="applies only to the 'overlap'"):
        resolve_chunk_settings("paragraph", 1000, 100)


def test_default_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ChunkingValidationError, match="must be smaller than chunk_size"):
        resolve_chunk_settings("overlap", 150)


def test_invalid_strategy_lists_valid_choices() -> None:
    with pytest.raises(ChunkingValidationError, match="overlap, sentence, paragraph"):
        resolve_chunk_settings("semantic")


# --- Successful indexing --------------------------------------------------------


def test_new_pdf_is_inserted_with_all_chunks_and_embeddings() -> None:
    service, store, embedder = make_service()

    result = service.index_file(SAMPLE_PDF, ChunkSettings("paragraph", 300, 0))

    assert result.status is IndexingStatus.INDEXED
    assert store.replaced == []
    [(document, chunks)] = store.inserted
    assert document.id == result.document_id
    assert document.filename == "sample.pdf"
    assert document.source_path == str(SAMPLE_PDF.resolve())
    assert document.file_hash == hashlib.sha256(SAMPLE_PDF.read_bytes()).hexdigest()
    assert len(document.content_hash) == 64
    assert document.file_size_bytes == SAMPLE_PDF.stat().st_size
    assert (document.split_strategy, document.chunk_size, document.overlap) == ("paragraph", 300, 0)
    assert (document.embedding_model, document.embedding_dimensions) == (
        EMBEDDING_MODEL,
        EMBEDDING_DIMENSIONS,
    )

    assert result.chunk_count == result.embedding_count == len(chunks) > 0
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert embedder.calls == [[c.text for c in chunks]]
    assert all(c.embedding == fake_vector(c.text) for c in chunks)
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2  # the second page starts a later chunk
    assert all(set(c.metadata) == {"start_char", "end_char"} for c in chunks)
    assert result.elapsed_seconds == pytest.approx(0.5)


def test_docx_chunks_have_no_page_number() -> None:
    service, store, _ = make_service()
    service.index_file(SAMPLE_DOCX, ChunkSettings("sentence", 300, 0))
    [(_, chunks)] = store.inserted
    assert chunks and all(c.page_number is None for c in chunks)


def test_overlap_settings_are_stored() -> None:
    service, store, _ = make_service()
    service.index_file(SAMPLE_PDF, ChunkSettings("overlap", 120, 30))
    [(document, chunks)] = store.inserted
    assert (document.split_strategy, document.chunk_size, document.overlap) == ("overlap", 120, 30)
    assert all(len(c.text) <= 120 for c in chunks)


def test_progress_reports_each_stage() -> None:
    service, _, _ = make_service()
    messages: list[str] = []
    service.index_file(SAMPLE_PDF, PARAGRAPH, progress=messages.append)
    assert messages[0] == "Extracting text from sample.pdf"
    assert messages[1].startswith("Generating embeddings for ")
    assert messages[2] == "Saving to database"


def test_no_duplicates_does_not_call_resolver() -> None:
    service, store, _ = make_service()

    def resolver(*args):
        raise AssertionError("resolver must not be called without duplicates")

    result = service.index_file(SAMPLE_PDF, PARAGRAPH, resolver=resolver)
    assert result.status is IndexingStatus.INDEXED
    assert len(store.inserted) == 1


# --- Validation before any work ----------------------------------------------------


def test_unsupported_file_is_rejected_before_lookup(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("text", encoding="utf-8")
    service, store, embedder = make_service()
    with pytest.raises(UnsupportedFileTypeError):
        service.index_file(path, PARAGRAPH)
    assert store.lookups == [] and embedder.calls == [] and store.writes == 0


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    service, store, _ = make_service()
    with pytest.raises(SourceFileNotFoundError):
        service.index_file(tmp_path / "missing.docx", PARAGRAPH)
    assert store.lookups == []


def test_invalid_settings_rejected_before_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import indexing_service

    def must_not_extract(path):
        raise AssertionError("extraction attempted with invalid settings")

    monkeypatch.setattr(indexing_service, "extract_document", must_not_extract)
    service, _, _ = make_service()
    with pytest.raises(ChunkingValidationError):
        service.index_file(SAMPLE_PDF, ChunkSettings("overlap", 100, 100))


def test_embedder_with_other_model_or_dimensions_is_rejected() -> None:
    class OtherDims(FakeEmbedder):
        dimensions = 1536

    class OtherModel(FakeEmbedder):
        model = "text-embedding-004"

    for embedder in (OtherDims(), OtherModel()):
        with pytest.raises(ConfigurationError):
            IndexingService(FakeStore(), embedder)


# --- Embedding failures: nothing is written -----------------------------------------


def test_embedding_failure_writes_nothing_for_new_document() -> None:
    embedder = FakeEmbedder(error=EmbeddingError("Gemini API error (503 UNAVAILABLE)"))
    service, store, _ = make_service(embedder=embedder)
    with pytest.raises(EmbeddingError):
        service.index_file(SAMPLE_PDF, PARAGRAPH)
    assert store.writes == 0


def test_embedding_failure_writes_nothing_on_replace() -> None:
    store = FakeStore([same_path_doc(SAMPLE_PDF)])
    embedder = FakeEmbedder(error=EmbeddingError("quota exceeded"))
    service, store, _ = make_service(store, embedder)
    with pytest.raises(EmbeddingError):
        service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE)
    assert store.writes == 0


@pytest.mark.parametrize(
    "transform",
    [
        lambda vectors: vectors[:-1],  # missing embedding
        lambda vectors: [v[:100] for v in vectors],  # wrong dimension
        lambda vectors: [[float("nan"), *v[1:]] for v in vectors],  # non-finite
    ],
)
def test_invalid_embeddings_are_rejected_before_writing(
    transform: Callable[[list[list[float]]], list[list[float]]],
) -> None:
    service, store, _ = make_service(embedder=FakeEmbedder(transform=transform))
    with pytest.raises(EmbeddingError, match="nothing was stored"):
        service.index_file(SAMPLE_PDF, PARAGRAPH)
    assert store.writes == 0


def test_store_failure_propagates() -> None:
    store = FakeStore(error=DatabaseOperationError("rolled back"))
    service, _, _ = make_service(store)
    with pytest.raises(DatabaseOperationError):
        service.index_file(SAMPLE_PDF, PARAGRAPH)


# --- Duplicate policies -------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "status"),
    [(DuplicatePolicy.SKIP, IndexingStatus.SKIPPED), (DuplicatePolicy.CANCEL, IndexingStatus.CANCELLED)],
)
def test_skip_and_cancel_change_nothing_and_send_nothing(
    policy: DuplicatePolicy, status: IndexingStatus
) -> None:
    existing = same_path_doc(SAMPLE_PDF)
    service, store, embedder = make_service(FakeStore([existing]))

    result = service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=policy)

    assert result.status is status
    assert result.document_id is None
    assert [c.document for c in result.candidates] == [existing]
    assert embedder.calls == []
    assert store.writes == 0


def test_rerun_of_identical_file_is_detected_by_path_and_both_hashes() -> None:
    first_service, first_store, _ = make_service()
    first_service.index_file(SAMPLE_PDF, PARAGRAPH)
    [(doc, _)] = first_store.inserted
    existing = make_stored(
        id=doc.id,
        source_path=doc.source_path,
        file_hash=doc.file_hash,
        content_hash=doc.content_hash,
    )
    service, store, _ = make_service(FakeStore([existing]))

    result = service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.SKIP)

    [candidate] = result.candidates
    assert candidate.reasons == (
        MatchReason.SOURCE_PATH,
        MatchReason.FILE_HASH,
        MatchReason.CONTENT_HASH,
    )


def test_replace_same_source_keeps_document_id() -> None:
    existing = same_path_doc(SAMPLE_PDF, split_strategy="overlap", chunk_size=500, overlap=50)
    service, store, embedder = make_service(FakeStore([existing]))

    result = service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE)

    assert result.status is IndexingStatus.REPLACED
    assert result.document_id == existing.id
    assert result.replaced == existing
    assert store.inserted == []
    [(target_id, document, chunks)] = store.replaced
    assert target_id == document.id == existing.id
    assert document.split_strategy == "paragraph"
    assert len(chunks) == result.chunk_count == result.embedding_count
    assert len(embedder.calls) == 1


def test_replace_single_content_match_at_other_path(make_docx) -> None:
    path = make_docx("moved.docx", ["Alpha paragraph.", "Beta paragraph."])
    service, _, _ = make_service()
    content_hash = service.prepare(path, PARAGRAPH).content_hash
    elsewhere = make_stored(source_path="/old/location.docx", content_hash=content_hash)
    service, store, _ = make_service(FakeStore([elsewhere]))

    result = service.index_file(path, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE)

    [(target_id, document, _)] = store.replaced
    assert target_id == elsewhere.id
    assert document.source_path == str(path.resolve())
    assert result.replaced.source_path == "/old/location.docx"


def test_replace_with_ambiguous_target_fails_before_embedding() -> None:
    service, _, _ = make_service()
    prepared = service.prepare(SAMPLE_PDF, PARAGRAPH)
    first = make_stored(source_path="/a.pdf", file_hash=prepared.file_hash)
    second = make_stored(source_path="/b.pdf", content_hash=prepared.content_hash)
    service, store, embedder = make_service(FakeStore([first, second]))

    with pytest.raises(DuplicateDocumentError, match="--replace-id"):
        service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE)
    assert embedder.calls == [] and store.writes == 0

    result = service.index_file(
        SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE, replace_id=second.id
    )
    assert result.document_id == second.id
    assert store.replaced[0][0] == second.id


def test_replace_id_that_matches_nothing_is_rejected() -> None:
    service, store, embedder = make_service()
    with pytest.raises(DuplicateDocumentError, match="nothing was replaced"):
        service.index_file(
            SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.REPLACE, replace_id=uuid4()
        )
    assert embedder.calls == [] and store.writes == 0


@pytest.mark.parametrize("policy", [DuplicatePolicy.ASK, DuplicatePolicy.SKIP, DuplicatePolicy.CANCEL])
def test_replace_id_requires_replace_policy(policy: DuplicatePolicy) -> None:
    service, store, _ = make_service()
    with pytest.raises(DuplicateDocumentError, match="'replace' policy"):
        service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=policy, replace_id=uuid4())
    assert store.lookups == []


def test_ask_without_terminal_fails_with_instructions() -> None:
    service, store, embedder = make_service(FakeStore([same_path_doc(SAMPLE_PDF)]))
    with pytest.raises(DuplicateDocumentError, match="--on-duplicate skip, replace, or cancel"):
        service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate=DuplicatePolicy.ASK, resolver=None)
    assert embedder.calls == [] and store.writes == 0


@pytest.mark.parametrize(
    ("decision", "status", "writes"),
    [
        (DuplicateDecision(DuplicateAction.SKIP), IndexingStatus.SKIPPED, 0),
        (DuplicateDecision(DuplicateAction.CANCEL), IndexingStatus.CANCELLED, 0),
        (DuplicateDecision(DuplicateAction.REPLACE), IndexingStatus.REPLACED, 1),
    ],
)
def test_ask_applies_resolver_decision(
    decision: DuplicateDecision, status: IndexingStatus, writes: int
) -> None:
    existing = same_path_doc(SAMPLE_PDF)
    service, store, _ = make_service(FakeStore([existing]))
    seen = []

    def resolver(prepared, candidates):
        seen.append((prepared.filename, [c.document.id for c in candidates]))
        return decision

    result = service.index_file(SAMPLE_PDF, PARAGRAPH, resolver=resolver)

    assert seen == [("sample.pdf", [existing.id])]
    assert result.status is status
    assert store.writes == writes


def test_ask_resolver_selects_target_among_several() -> None:
    service, _, _ = make_service()
    prepared = service.prepare(SAMPLE_PDF, PARAGRAPH)
    first = make_stored(source_path="/a.pdf", file_hash=prepared.file_hash)
    second = make_stored(source_path="/b.pdf", file_hash=prepared.file_hash)
    service, store, _ = make_service(FakeStore([first, second]))

    result = service.index_file(
        SAMPLE_PDF,
        PARAGRAPH,
        resolver=lambda p, c: DuplicateDecision(DuplicateAction.REPLACE, first.id),
    )
    assert result.document_id == first.id
    assert store.replaced[0][0] == first.id


def test_whitespace_only_difference_is_detected_by_content_hash(make_docx) -> None:
    original = make_docx("original.docx", ["Reset your password.", "Then sign in again."])
    reflowed = make_docx("reflowed.docx", ["Reset   your password.  Then sign in\tagain.  "])
    service, _, _ = make_service()
    first = service.prepare(original, PARAGRAPH)
    second = service.prepare(reflowed, PARAGRAPH)
    assert first.file_hash != second.file_hash
    assert first.content_hash == second.content_hash

    stored = make_stored(
        source_path=str(first.source_path),
        file_hash=first.file_hash,
        content_hash=first.content_hash,
    )
    service, store, _ = make_service(FakeStore([stored]))
    result = service.index_file(reflowed, PARAGRAPH, on_duplicate=DuplicatePolicy.SKIP)
    [candidate] = result.candidates
    assert candidate.reasons == (MatchReason.CONTENT_HASH,)
    assert store.writes == 0


def test_content_hash_uses_normalized_extracted_text() -> None:
    service, _, _ = make_service()
    prepared = service.prepare(SAMPLE_DOCX, PARAGRAPH)
    from src.extractors import extract_document

    assert prepared.content_hash == compute_content_hash(extract_document(SAMPLE_DOCX).text)


def test_policy_may_be_given_as_plain_string() -> None:
    existing = same_path_doc(SAMPLE_PDF)
    service, store, _ = make_service(FakeStore([existing]))
    result = service.index_file(SAMPLE_PDF, PARAGRAPH, on_duplicate="replace")  # type: ignore[arg-type]
    assert result.status is IndexingStatus.REPLACED
    assert store.replaced[0][0] == existing.id


# --- Integration: service + PostgreSQL repository --------------------------------------


def _snapshot(conn: psycopg.Connection, document_id: UUID) -> tuple[object, list[tuple]]:
    document = conn.execute(
        "SELECT id, filename, source_path, file_hash, content_hash, split_strategy, "
        "chunk_size, overlap, created_at, updated_at FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    chunks = conn.execute(
        "SELECT id, chunk_index, chunk_text, split_strategy, filename "
        "FROM document_chunks WHERE document_id = %s ORDER BY chunk_index",
        (document_id,),
    ).fetchall()
    return document, chunks


def _unique_paragraphs() -> list[str]:
    token = uuid4().hex
    return [
        f"Integration test document {token}.",
        "The VPN client must be restarted after every configuration change. " * 3,
        "Passwords expire every ninety days and must be reset from the portal. " * 3,
    ]


def _db_service(conn: psycopg.Connection, embedder: FakeEmbedder | None = None) -> IndexingService:
    return IndexingService(PostgresDocumentRepository(conn), embedder or FakeEmbedder())


@pytest.mark.integration
def test_integration_index_creates_document_and_all_chunks(db_conn, make_docx) -> None:
    path = make_docx("guide.docx", _unique_paragraphs())
    result = _db_service(db_conn).index_file(path, ChunkSettings("sentence", 200, 0))

    document, chunks = _snapshot(db_conn, result.document_id)
    assert document is not None
    assert document[2] == str(path.resolve())
    assert len(chunks) == result.chunk_count > 1
    assert [c[1] for c in chunks] == list(range(len(chunks)))
    assert {c[3] for c in chunks} == {"sentence"}
    assert {c[4] for c in chunks} == {"guide.docx"}
    count = db_conn.execute(
        "SELECT COUNT(*) FROM documents WHERE source_path = %s", (str(path.resolve()),)
    ).fetchone()[0]
    assert count == 1


@pytest.mark.integration
def test_integration_rerun_skip_and_ask_leave_database_unchanged(db_conn, make_docx) -> None:
    path = make_docx("guide.docx", _unique_paragraphs())
    service = _db_service(db_conn)
    result = service.index_file(path, PARAGRAPH)
    before = _snapshot(db_conn, result.document_id)

    skipped = service.index_file(path, PARAGRAPH, on_duplicate=DuplicatePolicy.SKIP)
    assert skipped.status is IndexingStatus.SKIPPED
    assert set(skipped.candidates[0].reasons) == set(MatchReason)
    with pytest.raises(DuplicateDocumentError):
        service.index_file(path, PARAGRAPH, on_duplicate=DuplicatePolicy.ASK)

    assert _snapshot(db_conn, result.document_id) == before


@pytest.mark.integration
def test_integration_replace_with_new_strategy_replaces_chunks(db_conn, make_docx) -> None:
    path = make_docx("guide.docx", _unique_paragraphs())
    service = _db_service(db_conn)
    first = service.index_file(path, ChunkSettings("sentence", 150, 0))
    old_document, old_chunks = _snapshot(db_conn, first.document_id)

    second = service.index_file(
        path, ChunkSettings("overlap", 300, 50), on_duplicate=DuplicatePolicy.REPLACE
    )

    assert second.status is IndexingStatus.REPLACED
    assert second.document_id == first.document_id
    new_document, new_chunks = _snapshot(db_conn, first.document_id)
    assert new_document[5:8] == ("overlap", 300, 50)
    assert new_document[8] == old_document[8]  # created_at kept
    assert new_document[9] > old_document[9]  # updated_at advanced
    assert len(new_chunks) == second.chunk_count
    assert {c[3] for c in new_chunks} == {"overlap"}
    assert not {c[0] for c in old_chunks} & {c[0] for c in new_chunks}


@pytest.mark.integration
def test_integration_whitespace_variant_detected_in_database(db_conn, make_docx) -> None:
    paragraphs = _unique_paragraphs()
    original = make_docx("original.docx", paragraphs)
    variant = make_docx("variant.docx", ["  ".join(paragraphs) + "   "])
    service = _db_service(db_conn)
    first = service.index_file(original, PARAGRAPH)

    result = service.index_file(variant, PARAGRAPH, on_duplicate=DuplicatePolicy.SKIP)

    assert result.status is IndexingStatus.SKIPPED
    [candidate] = result.candidates
    assert candidate.document.id == first.document_id
    assert candidate.reasons == (MatchReason.CONTENT_HASH,)


@pytest.mark.integration
def test_integration_embedding_failure_changes_nothing(db_conn, make_docx) -> None:
    path = make_docx("guide.docx", _unique_paragraphs())
    first = _db_service(db_conn).index_file(path, PARAGRAPH)
    before = _snapshot(db_conn, first.document_id)

    failing = _db_service(db_conn, FakeEmbedder(error=EmbeddingError("503 UNAVAILABLE")))
    with pytest.raises(EmbeddingError):
        failing.index_file(path, ChunkSettings("sentence", 100, 0), on_duplicate=DuplicatePolicy.REPLACE)
    assert _snapshot(db_conn, first.document_id) == before

    new_path = make_docx("new.docx", _unique_paragraphs())
    with pytest.raises(EmbeddingError):
        failing.index_file(new_path, PARAGRAPH)
    count = db_conn.execute(
        "SELECT COUNT(*) FROM documents WHERE source_path = %s", (str(new_path.resolve()),)
    ).fetchone()[0]
    assert count == 0


@pytest.mark.integration
def test_integration_sql_failure_during_replace_rolls_back(
    db_conn, make_docx, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_docx("guide.docx", _unique_paragraphs())
    service = _db_service(db_conn)
    first = service.index_file(path, PARAGRAPH)
    before = _snapshot(db_conn, first.document_id)

    original_insert = PostgresDocumentRepository._insert_chunks

    def insert_then_fail(cur, document, chunks, **kwargs):
        original_insert(cur, document, chunks, **kwargs)  # update + delete + inserts done
        cur.execute("SELECT 1 / 0")  # then a real SQL error in the same transaction

    monkeypatch.setattr(PostgresDocumentRepository, "_insert_chunks", staticmethod(insert_then_fail))
    with pytest.raises(DatabaseOperationError, match="rolled back"):
        service.index_file(
            path, ChunkSettings("sentence", 100, 0), on_duplicate=DuplicatePolicy.REPLACE
        )

    assert _snapshot(db_conn, first.document_id) == before

    new_path = make_docx("new.docx", _unique_paragraphs())
    with pytest.raises(DatabaseOperationError):
        service.index_file(new_path, PARAGRAPH)
    leftovers = db_conn.execute(
        "SELECT COUNT(*) FROM document_chunks WHERE filename = %s", ("new.docx",)
    ).fetchone()[0]
    documents = db_conn.execute(
        "SELECT COUNT(*) FROM documents WHERE source_path = %s", (str(new_path.resolve()),)
    ).fetchone()[0]
    assert (documents, leftovers) == (0, 0)

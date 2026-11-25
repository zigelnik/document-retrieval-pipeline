"""Tests for listing and deleting documents (``src/document_manager.py``).

Unit tests use an in-memory catalog. Tests marked ``integration`` use the
real PostgreSQL repository (``docker compose up -d``) and skip when the
database is unavailable.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest

from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.database import PostgresDocumentRepository
from src.document_manager import DocumentManager
from src.exceptions import DatabaseOperationError, DocumentNotFoundError
from src.models import NewChunk, NewDocument
from tests.fakes import FakeCatalog, make_stored

# --- Unit tests ---------------------------------------------------------------


def test_list_returns_catalog_documents_in_filename_order() -> None:
    b = make_stored(filename="b.pdf", source_path="/x/b.pdf")
    a = make_stored(filename="A.docx", source_path="/x/A.docx")
    assert DocumentManager(FakeCatalog([b, a])).list_documents() == [a, b]


def test_list_of_empty_catalog_is_empty() -> None:
    assert DocumentManager(FakeCatalog()).list_documents() == []


def test_get_document_returns_the_document() -> None:
    document = make_stored()
    assert DocumentManager(FakeCatalog([document])).get_document(document.id) == document


def test_get_unknown_document_raises_not_found_with_hint() -> None:
    missing = uuid4()
    with pytest.raises(DocumentNotFoundError) as exc_info:
        DocumentManager(FakeCatalog([make_stored()])).get_document(missing)
    message = str(exc_info.value)
    assert str(missing) in message
    assert "manage_documents.py --list" in message


def test_delete_returns_deleted_document_with_chunk_count() -> None:
    keep, target = make_stored(), make_stored(chunk_count=7)
    catalog = FakeCatalog([keep, target])

    deleted = DocumentManager(catalog).delete_document(target.id)

    assert deleted == target
    assert deleted.chunk_count == 7
    assert catalog.deleted == [target.id]
    assert catalog.documents == [keep]


def test_delete_unknown_document_raises_not_found_and_deletes_nothing() -> None:
    catalog = FakeCatalog([make_stored()])
    missing = uuid4()
    with pytest.raises(DocumentNotFoundError, match=str(missing)):
        DocumentManager(catalog).delete_document(missing)
    assert catalog.deleted == []
    assert len(catalog.documents) == 1


def test_database_errors_propagate() -> None:
    catalog = FakeCatalog(error=DatabaseOperationError("Could not list indexed documents."))
    with pytest.raises(DatabaseOperationError):
        DocumentManager(catalog).list_documents()


# --- Integration tests ----------------------------------------------------------


def _new_document(base: Path, name: str, **overrides) -> NewDocument:
    values = {
        "id": uuid4(),
        "filename": name,
        "source_path": str(base.resolve() / name),
        "file_hash": uuid4().hex * 2,
        "content_hash": uuid4().hex * 2,
        "file_size_bytes": 10,
        "split_strategy": "paragraph",
        "chunk_size": 1000,
        "overlap": 0,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
    }
    values.update(overrides)
    return NewDocument(**values)


def _chunks(count: int) -> list[NewChunk]:
    return [
        NewChunk(i, f"chunk {i}", [(i + 1) / 10.0] * EMBEDDING_DIMENSIONS, None)
        for i in range(count)
    ]


def _chunk_count(conn: psycopg.Connection, document_id: UUID) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM document_chunks WHERE document_id = %s", (document_id,)
    ).fetchone()[0]


@pytest.mark.integration
def test_integration_list_shows_all_fields_in_filename_order(
    isolated_db_conn, tmp_path: Path
) -> None:
    # Private temporary tables: the list contains exactly these documents.
    repo = PostgresDocumentRepository(isolated_db_conn)
    manager = DocumentManager(repo)
    assert manager.list_documents() == []

    beta = _new_document(tmp_path, "beta.pdf")
    alpha = _new_document(
        tmp_path, "Alpha.docx", split_strategy="overlap", chunk_size=500, overlap=50
    )
    repo.insert_document(beta, _chunks(3))
    repo.insert_document(alpha, _chunks(2))

    listed = manager.list_documents()

    assert [d.id for d in listed] == [alpha.id, beta.id]
    first = listed[0]
    assert (first.filename, first.source_path) == ("Alpha.docx", alpha.source_path)
    assert (first.split_strategy, first.chunk_size, first.overlap) == ("overlap", 500, 50)
    assert [d.chunk_count for d in listed] == [2, 3]
    assert all(isinstance(d.created_at, datetime) and d.created_at.tzinfo for d in listed)
    assert all(d.updated_at >= d.created_at for d in listed)


@pytest.mark.integration
def test_integration_get_document(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path, "doc.pdf")
    repo.insert_document(document, _chunks(4))

    stored = DocumentManager(repo).get_document(document.id)

    assert stored.id == document.id
    assert stored.chunk_count == 4
    assert repo.get_document(uuid4()) is None


@pytest.mark.integration
def test_integration_delete_cascades_to_chunks_and_keeps_other_documents(
    db_conn, tmp_path: Path
) -> None:
    # Runs against the real tables, so the schema's own ON DELETE CASCADE is used.
    repo = PostgresDocumentRepository(db_conn)
    target = _new_document(tmp_path, "target.pdf")
    other = _new_document(tmp_path, "other.pdf")
    repo.insert_document(target, _chunks(3))
    repo.insert_document(other, _chunks(2))
    assert _chunk_count(db_conn, target.id) == 3

    deleted = DocumentManager(repo).delete_document(target.id)

    assert deleted.id == target.id
    assert deleted.chunk_count == 3
    assert repo.get_document(target.id) is None
    assert _chunk_count(db_conn, target.id) == 0  # removed by the cascade
    assert repo.get_document(other.id).chunk_count == 2
    assert _chunk_count(db_conn, other.id) == 2


@pytest.mark.integration
def test_integration_delete_unknown_id_raises_not_found(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path, "doc.pdf")
    repo.insert_document(document, _chunks(1))

    with pytest.raises(DocumentNotFoundError):
        DocumentManager(repo).delete_document(uuid4())

    assert repo.get_document(document.id).chunk_count == 1


@pytest.mark.integration
def test_integration_failed_delete_rolls_back(db_conn, tmp_path: Path, monkeypatch) -> None:
    from src import database

    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path, "doc.pdf")
    repo.insert_document(document, _chunks(2))
    # Force the DELETE to fail after the row has been locked and read.
    monkeypatch.setattr(database, "_DELETE_DOCUMENT", "DELETE FROM no_such_table WHERE id = %s")

    with pytest.raises(DatabaseOperationError, match="rolled back"):
        repo.delete_document(document.id)

    assert repo.get_document(document.id).chunk_count == 2
    # The connection is usable again (the transaction ended).
    assert db_conn.execute("SELECT 1").fetchone()[0] == 1

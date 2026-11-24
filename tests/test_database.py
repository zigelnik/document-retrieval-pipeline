"""Tests for the database connection, health check, and document repository.

Unit tests mock the driver. Tests marked ``integration`` need the Docker
Compose database (``docker compose up -d``) and skip when it is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest

from src import database
from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.database import (
    DatabaseHealth,
    PostgresDocumentRepository,
    check_health,
    connect,
    run_health_check,
)
from src.exceptions import (
    ConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    DocumentNotFoundError,
)
from src.models import NewChunk, NewDocument

SECRET_URL = "postgresql://user:s3cret-pw@localhost:5432/db"


# --- Unit tests -----------------------------------------------------------


def test_connect_failure_raises_safe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_connect(*args, **kwargs):
        raise psycopg.OperationalError(f"connection to {SECRET_URL} failed")

    monkeypatch.setattr(database.psycopg, "connect", fake_connect)

    with pytest.raises(DatabaseConnectionError) as exc_info:
        connect(SECRET_URL)

    message = str(exc_info.value)
    assert "Could not connect to PostgreSQL" in message
    assert "s3cret-pw" not in message
    assert SECRET_URL not in message
    # The driver error (which may contain connection details) is not chained.
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


def test_connect_passes_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_connect(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return "conn"

    monkeypatch.setattr(database.psycopg, "connect", fake_connect)

    assert connect(SECRET_URL, connect_timeout=2) == "conn"
    assert captured == {"url": SECRET_URL, "connect_timeout": 2, "autocommit": False}

    assert connect(SECRET_URL, autocommit=True) == "conn"
    assert captured["autocommit"] is True


def test_main_reports_configuration_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing_url() -> str:
        raise ConfigurationError("POSTGRES_URL is not set.")

    monkeypatch.setattr(database, "get_postgres_url", missing_url)

    assert database.main() == 1
    captured = capsys.readouterr()
    assert "Error: POSTGRES_URL is not set." in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("vector_version", "missing", "expected"),
    [
        ("0.8.0", (), True),
        (None, (), False),
        ("0.8.0", ("document_chunks",), False),
    ],
)
def test_database_health_is_healthy(
    vector_version: str | None, missing: tuple[str, ...], expected: bool
) -> None:
    health = DatabaseHealth("16.0", vector_version, missing)
    assert health.is_healthy is expected


class _FakeConnection:
    autocommit = False


def test_repository_requires_autocommit_connection() -> None:
    with pytest.raises(ValueError, match="autocommit"):
        PostgresDocumentRepository(_FakeConnection())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("error", "expected_type", "expected_text"),
    [
        (psycopg.OperationalError("server closed s3cret-pw"), DatabaseConnectionError,
         "connection failed"),
        (psycopg.errors.UniqueViolation("Key (source_path)=(s3cret-pw)"), DatabaseOperationError,
         "same source path"),
        (psycopg.errors.CheckViolation("chunk text s3cret-pw"), DatabaseOperationError,
         "rolled back"),
    ],
)
def test_database_errors_are_concise_and_omit_driver_text(
    error: psycopg.Error, expected_type: type, expected_text: str
) -> None:
    converted = database._database_error(error, "save 'a.pdf'")
    assert isinstance(converted, expected_type)
    assert expected_text in str(converted)
    assert "Could not save 'a.pdf'" in str(converted)
    assert "s3cret-pw" not in str(converted)


# --- Integration tests ----------------------------------------------------


@pytest.mark.integration
def test_health_check_against_compose_database(postgres_url: str) -> None:
    health = run_health_check(postgres_url)

    assert health.vector_extension_version is not None
    assert health.missing_tables == ()
    assert health.is_healthy


@pytest.mark.integration
def test_schema_matches_spec(postgres_url: str) -> None:
    with connect(postgres_url) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT format_type(a.atttypid, a.atttypmod) "
            "FROM pg_attribute AS a "
            "WHERE a.attrelid = %s::regclass AND a.attname = %s",
            ("document_chunks", "embedding"),
        )
        assert cur.fetchone()[0] == "vector(768)"

        cur.execute(
            "SELECT confdeltype FROM pg_constraint "
            "WHERE conrelid = %s::regclass AND contype = 'f'",
            ("document_chunks",),
        )
        assert cur.fetchone()[0] == "c"  # ON DELETE CASCADE

        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = %s ORDER BY ordinal_position",
            ("document_chunks",),
        )
        columns = {r[0] for r in cur.fetchall()}
        assert {"id", "chunk_text", "embedding", "filename", "split_strategy",
                "created_at"} <= columns


@pytest.mark.integration
def test_check_health_reuses_open_connection(postgres_url: str) -> None:
    with connect(postgres_url) as conn:
        assert check_health(conn).is_healthy


# --- Repository integration tests -------------------------------------------


def _new_document(tmp_path: Path, name: str = "doc.pdf", **overrides) -> NewDocument:
    values = {
        "id": uuid4(),
        "filename": name,
        "source_path": str(tmp_path.resolve() / name),
        "file_hash": uuid4().hex * 2,
        "content_hash": uuid4().hex * 2,
        "file_size_bytes": 1234,
        "split_strategy": "paragraph",
        "chunk_size": 1000,
        "overlap": 0,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
    }
    values.update(overrides)
    return NewDocument(**values)


def _chunks(count: int, *, prefix: str = "chunk", page_number: int | None = 1) -> list[NewChunk]:
    return [
        NewChunk(
            chunk_index=i,
            text=f"{prefix} {i} text",
            embedding=[(i + 1) / 10.0] * EMBEDDING_DIMENSIONS,
            page_number=page_number,
            metadata={"start_char": i * 10, "end_char": i * 10 + 9},
        )
        for i in range(count)
    ]


def _rows(conn: psycopg.Connection, document_id: UUID) -> tuple[tuple | None, list[tuple]]:
    document = conn.execute(
        "SELECT filename, source_path, file_hash, content_hash, split_strategy, chunk_size, "
        "overlap, created_at, updated_at FROM documents WHERE id = %s",
        (document_id,),
    ).fetchone()
    chunks = conn.execute(
        "SELECT id, chunk_index, chunk_text, filename, split_strategy, page_number, metadata "
        "FROM document_chunks WHERE document_id = %s ORDER BY chunk_index",
        (document_id,),
    ).fetchall()
    return document, chunks


@pytest.mark.integration
def test_insert_document_stores_document_and_all_chunks(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path)
    repo.insert_document(document, _chunks(3))

    row, chunks = _rows(db_conn, document.id)
    assert row[:7] == (
        document.filename, document.source_path, document.file_hash,
        document.content_hash, "paragraph", 1000, 0,
    )
    assert [c[1] for c in chunks] == [0, 1, 2]
    assert [c[2] for c in chunks] == ["chunk 0 text", "chunk 1 text", "chunk 2 text"]
    assert {c[3] for c in chunks} == {"doc.pdf"}
    assert {c[4] for c in chunks} == {"paragraph"}
    assert chunks[1][5] == 1
    assert chunks[1][6] == {"start_char": 10, "end_char": 19}

    embedding = db_conn.execute(
        "SELECT embedding::text FROM document_chunks WHERE document_id = %s AND chunk_index = 2",
        (document.id,),
    ).fetchone()[0]
    values = [float(v) for v in embedding.strip("[]").split(",")]
    assert len(values) == EMBEDDING_DIMENSIONS
    assert values[0] == pytest.approx(0.3)


@pytest.mark.integration
def test_find_duplicate_candidates_matches_path_or_either_hash(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path)
    repo.insert_document(document, _chunks(2))
    unrelated = (str(tmp_path.resolve() / "none.pdf"), "0" * 64, "0" * 64)

    by_path = repo.find_duplicate_candidates(document.source_path, "0" * 64, "0" * 64)
    by_file = repo.find_duplicate_candidates(unrelated[0], document.file_hash, "0" * 64)
    by_text = repo.find_duplicate_candidates(unrelated[0], "0" * 64, document.content_hash)

    for found in (by_path, by_file, by_text):
        [stored] = found
        assert stored.id == document.id
        assert stored.chunk_count == 2
        assert stored.created_at is not None
    assert repo.find_duplicate_candidates(*unrelated) == []


@pytest.mark.integration
def test_replace_document_keeps_id_and_replaces_chunks(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    original = _new_document(tmp_path)
    repo.insert_document(original, _chunks(3))
    old_row, old_chunks = _rows(db_conn, original.id)

    replacement = _new_document(
        tmp_path, "moved.pdf", split_strategy="overlap", chunk_size=500, overlap=50
    )
    repo.replace_document(original.id, replacement, _chunks(2, prefix="new", page_number=None))

    row, chunks = _rows(db_conn, original.id)
    assert row[:7] == (
        "moved.pdf", replacement.source_path, replacement.file_hash,
        replacement.content_hash, "overlap", 500, 50,
    )
    assert row[7] == old_row[7]  # created_at kept
    assert row[8] > old_row[8]  # updated_at advanced
    assert [c[2] for c in chunks] == ["new 0 text", "new 1 text"]
    assert {c[3] for c in chunks} == {"moved.pdf"}
    assert {c[4] for c in chunks} == {"overlap"}
    assert {c[5] for c in chunks} == {None}
    assert not {c[0] for c in old_chunks} & {c[0] for c in chunks}
    exists = db_conn.execute(
        "SELECT COUNT(*) FROM documents WHERE id = %s", (replacement.id,)
    ).fetchone()[0]
    assert exists == 0  # the replacement's own id is not used


@pytest.mark.integration
def test_failed_replace_rolls_back_to_previous_version(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    original = _new_document(tmp_path)
    repo.insert_document(original, _chunks(3))
    before = _rows(db_conn, original.id)

    # The last chunk violates CHECK (page_number > 0) after the document UPDATE,
    # the chunk DELETE, and the first chunk INSERTs have already executed.
    bad_chunks = _chunks(2, prefix="new") + _chunks(3, prefix="bad", page_number=0)[2:]
    replacement = _new_document(tmp_path, "moved.pdf", split_strategy="sentence")

    with pytest.raises(DatabaseOperationError, match="rolled back"):
        repo.replace_document(original.id, replacement, bad_chunks)

    assert _rows(db_conn, original.id) == before


@pytest.mark.integration
def test_failed_insert_leaves_no_document_or_partial_chunks(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    document = _new_document(tmp_path)
    chunks = _chunks(3)
    chunks[2] = NewChunk(2, "   ", chunks[2].embedding, 1)  # violates CHECK (BTRIM(text) <> '')

    with pytest.raises(DatabaseOperationError):
        repo.insert_document(document, chunks)

    assert _rows(db_conn, document.id) == (None, [])


@pytest.mark.integration
def test_insert_with_existing_source_path_is_rejected(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    first = _new_document(tmp_path)
    repo.insert_document(first, _chunks(2))
    before = _rows(db_conn, first.id)

    second = _new_document(tmp_path)  # same name -> same source path, new id
    with pytest.raises(DatabaseOperationError, match="same source path"):
        repo.insert_document(second, _chunks(1))

    assert _rows(db_conn, first.id) == before
    assert _rows(db_conn, second.id) == (None, [])


@pytest.mark.integration
def test_replace_missing_document_raises_not_found(db_conn, tmp_path: Path) -> None:
    repo = PostgresDocumentRepository(db_conn)
    missing = uuid4()
    with pytest.raises(DocumentNotFoundError, match=str(missing)):
        repo.replace_document(missing, _new_document(tmp_path), _chunks(1))
    assert _rows(db_conn, missing) == (None, [])

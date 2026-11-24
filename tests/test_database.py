"""Tests for the database connection, health check, and document repository.

Unit tests mock the driver. Tests marked ``integration`` need the Docker
Compose database (``docker compose up -d``) and skip when it is unavailable.
"""

from __future__ import annotations

import psycopg
import pytest

from src import database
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
)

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

"""Shared pytest fixtures. Test doubles live in ``tests/fakes.py``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import psycopg
import pytest
from docx import Document

from src.config import get_postgres_url
from src.database import connect
from src.exceptions import ConfigurationError, DatabaseConnectionError


@pytest.fixture(scope="session")
def postgres_url() -> str:
    """Return a reachable POSTGRES_URL, or skip integration tests."""
    try:
        url = get_postgres_url()
    except ConfigurationError:
        pytest.skip("POSTGRES_URL is not configured; skipping integration test.")
    try:
        with connect(url, connect_timeout=3):
            pass
    except DatabaseConnectionError:
        pytest.skip("PostgreSQL is not reachable; run `docker compose up -d`.")
    return url


@pytest.fixture
def db_conn(postgres_url: str, tmp_path: Path) -> Iterator[psycopg.Connection]:
    """An autocommit connection to the Compose database.

    Integration tests store documents only under ``tmp_path``; every document
    whose source path starts with it is deleted afterwards (chunks cascade),
    so tests never touch other data in the database.
    """
    prefix = str(tmp_path.resolve())
    with connect(postgres_url, autocommit=True) as conn:
        try:
            yield conn
        finally:
            conn.execute(
                "DELETE FROM documents WHERE starts_with(source_path, %s)", (prefix,)
            )


@pytest.fixture
def isolated_db_conn(postgres_url: str) -> Iterator[psycopg.Connection]:
    """An autocommit connection that sees only empty, private copies of the tables.

    Search runs over *all* chunks, so search tests cannot share the development
    database's data. This fixture creates session-local temporary tables named
    ``documents`` and ``document_chunks`` with the same columns, constraints,
    and indexes (plus the cascading foreign key). PostgreSQL resolves
    unqualified table names in ``pg_temp`` first, so the application's SQL
    reads and writes only these copies on this connection. They are dropped
    when the connection closes; the real tables are never touched.

    ``CREATE ... LIKE`` briefly takes the weakest lock on the real tables; the
    lock timeout makes a test fail fast, rather than hang, if another session
    holds a conflicting lock.
    """
    with connect(postgres_url, autocommit=True) as conn:
        conn.execute("SET lock_timeout = '10s'")
        conn.execute("CREATE TEMP TABLE documents (LIKE documents INCLUDING ALL)")
        conn.execute("CREATE TEMP TABLE document_chunks (LIKE document_chunks INCLUDING ALL)")
        conn.execute(
            "ALTER TABLE pg_temp.document_chunks ADD FOREIGN KEY (document_id) "
            "REFERENCES pg_temp.documents (id) ON DELETE CASCADE"
        )
        yield conn


@pytest.fixture
def make_docx(tmp_path: Path) -> Callable[..., Path]:
    """Return a factory that writes a DOCX with the given paragraphs into ``tmp_path``."""

    def factory(name: str, paragraphs: Sequence[str]) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        document = Document()
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
        document.save(str(path))
        return path

    return factory

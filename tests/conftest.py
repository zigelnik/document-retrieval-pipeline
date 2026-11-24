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

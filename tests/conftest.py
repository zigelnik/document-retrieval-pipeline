"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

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

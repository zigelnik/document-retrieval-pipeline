"""Shared pytest fixtures."""

from __future__ import annotations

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

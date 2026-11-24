"""PostgreSQL connection and health check.

Run ``python -m src.database`` to verify that the database is reachable, that
the pgvector extension is installed, and that the schema tables exist.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import psycopg

from src.config import get_postgres_url
from src.exceptions import ConfigurationError, DatabaseConnectionError

REQUIRED_TABLES: tuple[str, ...] = ("documents", "document_chunks")
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5

_CONNECT_FAILED_MESSAGE = (
    "Could not connect to PostgreSQL. Check that the database is running "
    "(docker compose up -d) and that the host, port, and credentials in "
    "POSTGRES_URL are correct."
)


@dataclass(frozen=True)
class DatabaseHealth:
    """Result of a database health check."""

    server_version: str
    vector_extension_version: str | None
    missing_tables: tuple[str, ...]

    @property
    def is_healthy(self) -> bool:
        """True when pgvector is installed and all required tables exist."""
        return self.vector_extension_version is not None and not self.missing_tables


def connect(
    postgres_url: str | None = None,
    *,
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_SECONDS,
    autocommit: bool = False,
) -> psycopg.Connection:
    """Open a new PostgreSQL connection.

    Args:
        postgres_url: Connection URL. Defaults to ``POSTGRES_URL`` from configuration.
        connect_timeout: Seconds to wait before giving up on the connection.
        autocommit: Open the connection in autocommit mode, so that explicit
            ``conn.transaction()`` blocks are real top-level transactions.

    Raises:
        ConfigurationError: If no URL is given and ``POSTGRES_URL`` is not configured.
        DatabaseConnectionError: If the connection fails. The message never
            includes the URL or password.
    """
    url = postgres_url if postgres_url is not None else get_postgres_url()
    try:
        return psycopg.connect(url, connect_timeout=connect_timeout, autocommit=autocommit)
    except psycopg.Error:
        # Suppress the driver error: its text can include connection details.
        raise DatabaseConnectionError(_CONNECT_FAILED_MESSAGE) from None


def check_health(conn: psycopg.Connection) -> DatabaseHealth:
    """Inspect the server version, pgvector extension, and required tables.

    Raises:
        DatabaseConnectionError: If any inspection query fails.
    """
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_setting('server_version')")
            server_version = cur.fetchone()[0]

            cur.execute(
                "SELECT extversion FROM pg_extension WHERE extname = %s",
                ("vector",),
            )
            row = cur.fetchone()
            vector_version = row[0] if row else None

            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = ANY(%s)",
                (list(REQUIRED_TABLES),),
            )
            present = {r[0] for r in cur.fetchall()}
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            f"Database health check query failed ({type(exc).__name__})."
        ) from None

    missing = tuple(t for t in REQUIRED_TABLES if t not in present)
    return DatabaseHealth(server_version, vector_version, missing)


def run_health_check(postgres_url: str | None = None) -> DatabaseHealth:
    """Connect, run :func:`check_health`, and close the connection."""
    with connect(postgres_url) as conn:
        return check_health(conn)


def main() -> int:
    """Print a concise health report. Returns a process exit code."""
    try:
        health = run_health_check()
    except (ConfigurationError, DatabaseConnectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Connected to PostgreSQL {health.server_version}")
    if health.vector_extension_version:
        print(f"pgvector extension: {health.vector_extension_version}")
    else:
        print("pgvector extension: NOT INSTALLED")
    if health.missing_tables:
        print(f"Missing tables: {', '.join(health.missing_tables)} (apply db/init.sql)")
    else:
        print(f"Schema tables present: {', '.join(REQUIRED_TABLES)}")
    print("Database health: OK" if health.is_healthy else "Database health: FAILED")
    return 0 if health.is_healthy else 1


if __name__ == "__main__":
    sys.exit(main())

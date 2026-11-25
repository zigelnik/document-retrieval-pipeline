"""PostgreSQL connection, health check, and the document/chunk repository.

Run ``python -m src.database`` to verify that the database is reachable, that
the pgvector extension is installed, and that the schema tables exist.

The repository stores, lists, and deletes documents with their chunks and
runs the exact nearest-neighbor vector search used by ``src.search_service``.

Every SQL statement binds values as psycopg parameters; nothing user-controlled
is interpolated into SQL text.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import errors as pg_errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.config import get_postgres_url
from src.exceptions import (
    ConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    DocumentNotFoundError,
)
from src.models import NewChunk, NewDocument, SearchResult, SearchScope, StoredDocument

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
        autocommit: Open the connection in autocommit mode. Required by
            :class:`PostgresDocumentRepository`, which opens explicit
            transactions for writes.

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


# --- Document/chunk repository ----------------------------------------------

_DOCUMENT_COLUMNS = (
    "id, filename, source_path, file_hash, content_hash, file_size_bytes, "
    "split_strategy, chunk_size, overlap, embedding_model, embedding_dimensions"
)

# Every stored-document read selects the same columns plus its chunk count.
_SELECT_STORED_DOCUMENTS = f"""
    SELECT d.{_DOCUMENT_COLUMNS.replace(", ", ", d.")},
           d.created_at, d.updated_at,
           (SELECT COUNT(*) FROM document_chunks AS c WHERE c.document_id = d.id)
               AS chunk_count
    FROM documents AS d
"""

_SELECT_DUPLICATE_CANDIDATES = (
    _SELECT_STORED_DOCUMENTS
    + """
    WHERE d.source_path = %s OR d.file_hash = %s OR d.content_hash = %s
    ORDER BY d.created_at, d.id
    """
)

# Filename first (case-insensitive) for easy scanning; the unique source path
# makes the order deterministic.
_LIST_DOCUMENTS = _SELECT_STORED_DOCUMENTS + " ORDER BY lower(d.filename), d.source_path"

_GET_DOCUMENT = _SELECT_STORED_DOCUMENTS + " WHERE d.id = %s"

# Locks the row so the chunk count reported for a deletion is the count that
# the cascade actually deletes (a concurrent replace waits for this transaction).
_GET_DOCUMENT_FOR_UPDATE = _GET_DOCUMENT + " FOR UPDATE OF d"

_DELETE_DOCUMENT = "DELETE FROM documents WHERE id = %s"

_INSERT_DOCUMENT = f"""
    INSERT INTO documents ({_DOCUMENT_COLUMNS})
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_LOCK_DOCUMENT = "SELECT id FROM documents WHERE id = %s FOR UPDATE"

_UPDATE_DOCUMENT = """
    UPDATE documents
    SET filename = %s, source_path = %s, file_hash = %s, content_hash = %s,
        file_size_bytes = %s, split_strategy = %s, chunk_size = %s, overlap = %s,
        embedding_model = %s, embedding_dimensions = %s, updated_at = NOW()
    WHERE id = %s
"""

_DELETE_CHUNKS = "DELETE FROM document_chunks WHERE document_id = %s"

_INSERT_CHUNK = """
    INSERT INTO document_chunks
        (document_id, chunk_index, chunk_text, embedding, filename,
         split_strategy, page_number, metadata)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""

# Search scope shared by the count and search queries: every chunk whose
# document was embedded with the query's model, optionally restricted to one
# filename (case-insensitive exact match). A NULL filename disables the filter,
# so the SQL text is static and all values are bound parameters.
_SEARCH_SCOPE = """
    FROM document_chunks AS c
    JOIN documents AS d ON d.id = c.document_id
    WHERE d.embedding_model = %(model)s
      AND (%(filename)s::text IS NULL OR lower(c.filename) = lower(%(filename)s::text))
"""

_COUNT_SEARCHABLE_CHUNKS = (
    "SELECT COUNT(*) AS chunk_count, COUNT(DISTINCT c.document_id) AS document_count"
    + _SEARCH_SCOPE
)

# Exact nearest-neighbor search by cosine distance (pgvector ``<=>``); no ANN
# index, so ranking is exact. ``c.id`` breaks ties deterministically.
_SEARCH_CHUNKS = (
    """
    SELECT c.id AS chunk_id, c.document_id, c.filename, d.source_path,
           c.chunk_index, c.split_strategy, c.page_number, c.chunk_text,
           1 - (c.embedding <=> %(query)s::vector) AS cosine_similarity
    """
    + _SEARCH_SCOPE
    + """
    ORDER BY c.embedding <=> %(query)s::vector, c.id
    LIMIT %(limit)s
    """
)


class PostgresDocumentRepository:
    """Read and write documents and their chunks in PostgreSQL/pgvector.

    Each write method runs in a single transaction: either the document row
    and all of its chunks are stored, or nothing changes. On failure the
    transaction is rolled back before the error is raised.
    """

    def __init__(self, conn: psycopg.Connection) -> None:
        """Wrap an open connection and register the pgvector type adapter on it.

        Args:
            conn: A connection opened with ``autocommit=True`` (see :func:`connect`),
                so that each write's explicit transaction is a real, top-level
                transaction rather than a savepoint.

        Raises:
            ValueError: If the connection is not in autocommit mode.
            DatabaseConnectionError: If the pgvector type cannot be registered.
        """
        if not conn.autocommit:
            raise ValueError("PostgresDocumentRepository requires an autocommit connection.")
        try:
            register_vector(conn)
        except psycopg.Error:
            raise DatabaseConnectionError(
                "Could not register the pgvector type. Check that the vector "
                "extension is installed (apply db/init.sql)."
            ) from None
        self._conn = conn

    def find_duplicate_candidates(
        self, source_path: str, file_hash: str, content_hash: str
    ) -> list[StoredDocument]:
        """Return stored documents with the same source path, file hash, or content hash.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If the query fails.
        """
        try:
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(_SELECT_DUPLICATE_CANDIDATES, (source_path, file_hash, content_hash))
                rows = cur.fetchall()
        except psycopg.Error as exc:
            raise _database_error(exc, "look up existing documents") from None
        return [_stored_document(row) for row in rows]

    def insert_document(self, document: NewDocument, chunks: Sequence[NewChunk]) -> None:
        """Insert a new document and all of its chunks in one transaction.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If any statement fails (nothing is stored).
        """
        try:
            with self._conn.transaction(), self._conn.cursor() as cur:
                cur.execute(_INSERT_DOCUMENT, _document_values(document))
                self._insert_chunks(cur, document, chunks)
        except psycopg.Error as exc:
            raise _database_error(exc, f"save '{document.filename}'") from None

    def replace_document(
        self, document_id: UUID, document: NewDocument, chunks: Sequence[NewChunk]
    ) -> None:
        """Replace a stored document's values and chunks in one transaction.

        The stored row keeps ``document_id`` and its ``created_at``; every other
        column is overwritten from ``document`` (whose own ``id`` is ignored)
        and ``updated_at`` is set to now. All old chunks are deleted and the
        new chunks inserted. On failure the previous version stays intact.

        Raises:
            DocumentNotFoundError: If ``document_id`` no longer exists.
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If any statement fails (nothing changes).
        """
        try:
            with self._conn.transaction(), self._conn.cursor() as cur:
                cur.execute(_LOCK_DOCUMENT, (document_id,))
                if cur.fetchone() is None:
                    raise DocumentNotFoundError(
                        f"Document {document_id} no longer exists; nothing was replaced."
                    )
                cur.execute(_UPDATE_DOCUMENT, (*_document_values(document)[1:], document_id))
                cur.execute(_DELETE_CHUNKS, (document_id,))
                self._insert_chunks(cur, document, chunks, document_id=document_id)
        except psycopg.Error as exc:
            raise _database_error(exc, f"replace document {document_id}") from None

    def list_documents(self) -> list[StoredDocument]:
        """Return every stored document with its chunk count, ordered by filename.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If the query fails.
        """
        try:
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(_LIST_DOCUMENTS)
                rows = cur.fetchall()
        except psycopg.Error as exc:
            raise _database_error(exc, "list indexed documents") from None
        return [_stored_document(row) for row in rows]

    def get_document(self, document_id: UUID) -> StoredDocument | None:
        """Return one stored document with its chunk count, or ``None`` if absent.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If the query fails.
        """
        try:
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(_GET_DOCUMENT, (document_id,))
                row = cur.fetchone()
        except psycopg.Error as exc:
            raise _database_error(exc, f"look up document {document_id}") from None
        return _stored_document(row) if row is not None else None

    def delete_document(self, document_id: UUID) -> StoredDocument | None:
        """Delete a document; its chunks are deleted by the foreign key cascade.

        Runs in one transaction: the row is locked, read (with its chunk
        count), and deleted. On failure nothing is deleted.

        Returns:
            The document as it was when deleted, or ``None`` if it did not exist.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If any statement fails (nothing is deleted).
        """
        try:
            with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(_GET_DOCUMENT_FOR_UPDATE, (document_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                cur.execute(_DELETE_DOCUMENT, (document_id,))
        except psycopg.Error as exc:
            raise _database_error(exc, f"delete document {document_id}") from None
        return _stored_document(row)

    def count_searchable_chunks(
        self, embedding_model: str, filename: str | None = None
    ) -> SearchScope:
        """Count the chunks (and their documents) that a search would run over.

        Args:
            embedding_model: Only chunks of documents embedded with this model count.
            filename: Optional case-insensitive exact filename filter.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If the query fails.
        """
        try:
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    _COUNT_SEARCHABLE_CHUNKS, {"model": embedding_model, "filename": filename}
                )
                row = cur.fetchone()
        except psycopg.Error as exc:
            raise _database_error(exc, "count indexed chunks") from None
        return SearchScope(chunk_count=row["chunk_count"], document_count=row["document_count"])

    def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        embedding_model: str,
        filename: str | None = None,
    ) -> list[SearchResult]:
        """Return the ``top_k`` chunks nearest to ``query_embedding`` by cosine distance.

        Results are ordered from most to least similar. Only chunks of
        documents embedded with ``embedding_model`` are compared, so the query
        vector is never ranked against vectors from another model.

        Args:
            query_embedding: The query vector (same model and dimensions as the chunks).
            top_k: Maximum number of results.
            embedding_model: Model the query vector was produced with.
            filename: Optional case-insensitive exact filename filter.

        Raises:
            DatabaseConnectionError: If the connection is lost.
            DatabaseOperationError: If the query fails.
        """
        params = {
            "query": Vector(list(query_embedding)),
            "model": embedding_model,
            "filename": filename,
            "limit": top_k,
        }
        try:
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(_SEARCH_CHUNKS, params)
                rows = cur.fetchall()
        except psycopg.Error as exc:
            raise _database_error(exc, "search indexed chunks") from None
        return [_search_result(row) for row in rows]

    @staticmethod
    def _insert_chunks(
        cur: psycopg.Cursor,
        document: NewDocument,
        chunks: Sequence[NewChunk],
        *,
        document_id: UUID | None = None,
    ) -> None:
        owner_id = document_id if document_id is not None else document.id
        cur.executemany(
            _INSERT_CHUNK,
            [
                (
                    owner_id,
                    chunk.chunk_index,
                    chunk.text,
                    Vector(list(chunk.embedding)),
                    document.filename,
                    document.split_strategy,
                    chunk.page_number,
                    Jsonb(dict(chunk.metadata)),
                )
                for chunk in chunks
            ],
        )


def _document_values(document: NewDocument) -> tuple[object, ...]:
    """Column values in :data:`_DOCUMENT_COLUMNS` order."""
    return (
        document.id,
        document.filename,
        document.source_path,
        document.file_hash,
        document.content_hash,
        document.file_size_bytes,
        document.split_strategy,
        document.chunk_size,
        document.overlap,
        document.embedding_model,
        document.embedding_dimensions,
    )


def _stored_document(row: dict[str, object]) -> StoredDocument:
    return StoredDocument(
        id=row["id"],
        filename=row["filename"],
        source_path=row["source_path"],
        file_hash=row["file_hash"],
        content_hash=row["content_hash"],
        file_size_bytes=row["file_size_bytes"],
        split_strategy=row["split_strategy"],
        chunk_size=row["chunk_size"],
        overlap=row["overlap"],
        embedding_model=row["embedding_model"],
        embedding_dimensions=row["embedding_dimensions"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        chunk_count=row["chunk_count"],
    )


def _search_result(row: dict[str, object]) -> SearchResult:
    return SearchResult(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        filename=row["filename"],
        source_path=row["source_path"],
        chunk_index=row["chunk_index"],
        split_strategy=row["split_strategy"],
        page_number=row["page_number"],
        chunk_text=row["chunk_text"],
        cosine_similarity=float(row["cosine_similarity"]),
    )


def _database_error(exc: psycopg.Error, action: str) -> Exception:
    """Convert a driver error into a concise application error.

    Driver messages are not included: they can contain row values (such as
    document text) or connection details.
    """
    if isinstance(exc, psycopg.OperationalError):
        return DatabaseConnectionError(
            f"Could not {action}: the database connection failed ({type(exc).__name__}). "
            "No changes were made."
        )
    if isinstance(exc, pg_errors.UniqueViolation):
        return DatabaseOperationError(
            f"Could not {action}: a document with the same source path or chunk index "
            "already exists (it may have been saved concurrently). The transaction was "
            "rolled back; no changes were made."
        )
    return DatabaseOperationError(
        f"Could not {action}: database error ({type(exc).__name__}). "
        "The transaction was rolled back; no changes were made."
    )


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

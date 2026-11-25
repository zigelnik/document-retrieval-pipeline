"""List and delete indexed documents.

The service turns "no such document" into :class:`DocumentNotFoundError` with
a helpful message; the CLI (``manage_documents.py``) only parses arguments,
asks for confirmation, and renders output.

Deleting a document removes its row from ``documents``; its chunks are deleted
by the ``ON DELETE CASCADE`` foreign key on ``document_chunks``. Individual
chunk deletion and delete-all are out of scope.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from src.exceptions import DocumentNotFoundError
from src.models import StoredDocument


class DocumentCatalog(Protocol):
    """Persistence operations the manager needs (see ``PostgresDocumentRepository``)."""

    def list_documents(self) -> list[StoredDocument]: ...

    def get_document(self, document_id: UUID) -> StoredDocument | None: ...

    def delete_document(self, document_id: UUID) -> StoredDocument | None: ...


class DocumentManager:
    """Inspect and delete stored documents."""

    def __init__(self, catalog: DocumentCatalog) -> None:
        self._catalog = catalog

    def list_documents(self) -> list[StoredDocument]:
        """Return all indexed documents with their chunk counts, ordered by filename.

        Raises:
            DatabaseConnectionError, DatabaseOperationError: A database failure.
        """
        return self._catalog.list_documents()

    def get_document(self, document_id: UUID) -> StoredDocument:
        """Return one indexed document with its chunk count.

        Raises:
            DocumentNotFoundError: If no document has this ID.
            DatabaseConnectionError, DatabaseOperationError: A database failure.
        """
        document = self._catalog.get_document(document_id)
        if document is None:
            raise _not_found(document_id)
        return document

    def delete_document(self, document_id: UUID) -> StoredDocument:
        """Delete a document and, through the cascade, all of its chunks.

        Returns:
            The deleted document; ``chunk_count`` is the number of chunks deleted.

        Raises:
            DocumentNotFoundError: If no document has this ID (nothing is deleted).
            DatabaseConnectionError, DatabaseOperationError: A database failure
                (the transaction is rolled back; nothing is deleted).
        """
        deleted = self._catalog.delete_document(document_id)
        if deleted is None:
            raise _not_found(document_id)
        return deleted


def _not_found(document_id: UUID) -> DocumentNotFoundError:
    return DocumentNotFoundError(
        f"No indexed document has the ID {document_id}. "
        "Run manage_documents.py --list to see document IDs."
    )

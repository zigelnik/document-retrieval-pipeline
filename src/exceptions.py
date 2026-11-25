"""Application-specific exceptions.

Messages must be safe to show to the user: they never contain secrets,
environment variable values, or full connection URLs.
"""


class DocumentPipelineError(Exception):
    """Base class for all expected application errors."""


class ConfigurationError(DocumentPipelineError):
    """A required setting is missing or invalid."""


class DatabaseConnectionError(DocumentPipelineError):
    """The PostgreSQL database could not be reached or queried."""


class SourceFileNotFoundError(DocumentPipelineError):
    """The input path does not exist or is not the expected kind.

    Raised for a document path that is not a regular file, and for a folder
    path that does not exist, is not a folder, or cannot be listed.
    """


class UnsupportedFileTypeError(DocumentPipelineError):
    """The input document has an extension other than .pdf or .docx."""


class DocumentExtractionError(DocumentPipelineError):
    """The document is corrupt, encrypted, or otherwise unreadable."""


class NoExtractableTextError(DocumentPipelineError):
    """The document was read successfully but contains no usable text."""


class ChunkingValidationError(DocumentPipelineError):
    """The chunking strategy or its size/overlap settings are invalid."""


class EmbeddingError(DocumentPipelineError):
    """Embeddings could not be generated or the returned vectors are invalid."""


class EmbeddingInputTooLongError(EmbeddingError):
    """An input text exceeds the embedding model's per-input token limit."""


class EmbeddingQuotaExceededError(EmbeddingError):
    """The Gemini API quota is used up and waiting a short time will not help.

    Raised immediately when the daily quota is exhausted (or the API asks for
    a long wait), and after the bounded waits for the per-minute limit run out.
    ``retry_after_seconds`` is the wait the API suggested, if it gave one.
    """

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class DatabaseOperationError(DocumentPipelineError):
    """A database query or write failed; any open transaction was rolled back."""


class DuplicateDocumentError(DocumentPipelineError):
    """A duplicate was found and the requested action cannot be applied safely.

    Raised, for example, when ``ask`` is requested without an interactive
    terminal, or when the replacement target is ambiguous or invalid.
    """


class DocumentNotFoundError(DocumentPipelineError):
    """The referenced stored document does not exist."""


class SearchValidationError(DocumentPipelineError):
    """A search request is invalid: empty query, top-k out of range, or empty filename."""

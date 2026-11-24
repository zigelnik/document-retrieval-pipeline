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

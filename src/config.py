"""Application configuration.

Secrets (the Gemini API key and the PostgreSQL URL) are read from environment
variables, optionally loaded from a local ``.env`` file. Non-secret defaults
live here as constants.

Error messages name the missing/invalid variable but never echo its value.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from src.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# Environment variable names.
GEMINI_API_KEY_VAR = "GEMINI_API_KEY"
POSTGRES_URL_VAR = "POSTGRES_URL"

# Non-secret defaults (docs/PROJECT_SPEC.md section 11).
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_MAX_INPUT_TOKENS = 2048  # Per-input limit of gemini-embedding-001.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200
DEFAULT_TOP_K = 5
MAX_TOP_K = 100

_PLACEHOLDER_VALUES = frozenset({"replace_me"})
_POSTGRES_SCHEMES = frozenset({"postgresql", "postgres"})


def load_env_file(path: Path | None = None) -> bool:
    """Load variables from a ``.env`` file into ``os.environ``.

    Existing environment variables take precedence and are not overridden.

    Args:
        path: The file to load. Defaults to ``.env`` in the project root.

    Returns:
        True if the file existed and was loaded, otherwise False.
    """
    return load_dotenv(dotenv_path=path or DEFAULT_ENV_FILE, override=False)


@lru_cache(maxsize=1)
def _load_default_env_file_once() -> None:
    load_env_file()


def _environment(env: Mapping[str, str] | None) -> Mapping[str, str]:
    """Return the mapping to read from, loading ``.env`` for the real environment."""
    if env is not None:
        return env
    _load_default_env_file_once()
    return os.environ


def _require(name: str, env: Mapping[str, str]) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        raise ConfigurationError(
            f"{name} is not set. Copy .env.example to .env and set {name}."
        )
    if value in _PLACEHOLDER_VALUES:
        raise ConfigurationError(
            f"{name} still contains the placeholder value from .env.example. "
            f"Set a real value in .env."
        )
    return value


def get_gemini_api_key(env: Mapping[str, str] | None = None) -> str:
    """Return the Gemini API key.

    Args:
        env: Mapping to read from. Defaults to ``os.environ`` after loading ``.env``.

    Raises:
        ConfigurationError: If the key is missing, empty, or still a placeholder.
    """
    return _require(GEMINI_API_KEY_VAR, _environment(env))


def get_postgres_url(env: Mapping[str, str] | None = None) -> str:
    """Return the PostgreSQL connection URL.

    Args:
        env: Mapping to read from. Defaults to ``os.environ`` after loading ``.env``.

    Raises:
        ConfigurationError: If the URL is missing, empty, or not a PostgreSQL URL.
    """
    url = _require(POSTGRES_URL_VAR, _environment(env))
    try:
        parts = urlsplit(url)
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in _POSTGRES_SCHEMES or not parts.hostname:
        raise ConfigurationError(
            f"{POSTGRES_URL_VAR} must be a URL of the form "
            "postgresql://USER:PASSWORD@HOST:PORT/DATABASE."
        )
    return url

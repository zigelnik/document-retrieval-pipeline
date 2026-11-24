"""Tests for configuration loading and validation."""

from __future__ import annotations

import os

import pytest

from src import config
from src.config import get_gemini_api_key, get_postgres_url, load_env_file
from src.exceptions import ConfigurationError

VALID_URL = "postgresql://user:s3cret-pw@localhost:5432/db"


# --- GEMINI_API_KEY -------------------------------------------------------


def test_gemini_api_key_returns_stripped_value() -> None:
    assert get_gemini_api_key({"GEMINI_API_KEY": "  abc123  "}) == "abc123"


@pytest.mark.parametrize("env", [{}, {"GEMINI_API_KEY": ""}, {"GEMINI_API_KEY": "  \t "}])
def test_gemini_api_key_missing_or_blank_raises(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        get_gemini_api_key(env)


def test_gemini_api_key_placeholder_raises() -> None:
    with pytest.raises(ConfigurationError, match="placeholder"):
        get_gemini_api_key({"GEMINI_API_KEY": "replace_me"})


# --- POSTGRES_URL ---------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [VALID_URL, "postgres://user:pw@db.internal/app", "postgresql://user@127.0.0.1/app"],
)
def test_postgres_url_accepts_valid_urls(url: str) -> None:
    assert get_postgres_url({"POSTGRES_URL": url}) == url


@pytest.mark.parametrize("env", [{}, {"POSTGRES_URL": ""}, {"POSTGRES_URL": "   "}])
def test_postgres_url_missing_or_blank_raises(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError, match="POSTGRES_URL is not set"):
        get_postgres_url(env)


@pytest.mark.parametrize(
    "url",
    [
        "mysql://user:s3cret-pw@localhost/db",
        "localhost:5432/db",
        "postgresql:///db-without-host",
        "http://user:s3cret-pw@[bad-ipv6/db",
    ],
)
def test_postgres_url_invalid_raises_without_leaking_value(url: str) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        get_postgres_url({"POSTGRES_URL": url})
    message = str(exc_info.value)
    assert "POSTGRES_URL must be a URL" in message
    assert url not in message
    assert "s3cret-pw" not in message


def test_error_messages_never_contain_secret_values() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        get_gemini_api_key({"POSTGRES_URL": VALID_URL})
    assert "s3cret-pw" not in str(exc_info.value)


# --- .env loading ---------------------------------------------------------


def test_load_env_file_loads_values(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # setenv first so monkeypatch records the original state and restores it
    # afterwards; delenv alone records nothing when the variable is unset, and
    # the value written by load_env_file would leak into later tests.
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    monkeypatch.delenv("GEMINI_API_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\n", encoding="utf-8")

    assert load_env_file(env_file) is True
    assert get_gemini_api_key(os.environ) == "from-file"


def test_load_env_file_does_not_override_existing_env(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\n", encoding="utf-8")

    load_env_file(env_file)

    assert os.environ["GEMINI_API_KEY"] == "from-shell"


def test_load_env_file_missing_file_returns_false(tmp_path) -> None:
    assert load_env_file(tmp_path / "does-not-exist.env") is False


# --- Non-secret defaults --------------------------------------------------


def test_non_secret_defaults_match_spec() -> None:
    assert config.EMBEDDING_MODEL == "gemini-embedding-001"
    assert config.EMBEDDING_DIMENSIONS == 768
    assert config.EMBEDDING_MAX_INPUT_TOKENS == 2048
    assert config.DEFAULT_CHUNK_SIZE == 1000
    assert config.DEFAULT_OVERLAP == 200
    assert 0 <= config.DEFAULT_OVERLAP < config.DEFAULT_CHUNK_SIZE
    assert config.DEFAULT_TOP_K == 5
    assert config.MAX_TOP_K == 100

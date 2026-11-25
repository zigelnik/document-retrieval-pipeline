"""Tests for the CLI helpers in ``src/terminal.py``.

``stdin_is_interactive`` is covered in ``test_index_documents_cli.py``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from src.terminal import document_id_argument, format_settings, format_timestamp, plural


def test_document_id_argument_accepts_uuid() -> None:
    value = uuid4()
    assert document_id_argument(str(value)) == value
    assert document_id_argument(str(value).upper()) == value


@pytest.mark.parametrize("text", ["", "abc", "1234", str(uuid4())[:-1]])
def test_document_id_argument_rejects_non_uuid(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="must be a document UUID"):
        document_id_argument(text)


@pytest.mark.parametrize(
    ("strategy", "overlap", "expected"),
    [
        ("overlap", 200, "overlap, size 1000, overlap 200"),
        ("sentence", 0, "sentence, size 1000"),
        ("paragraph", 0, "paragraph, size 1000"),
    ],
)
def test_format_settings(strategy: str, overlap: int, expected: str) -> None:
    assert format_settings(strategy, 1000, overlap) == expected


def test_plural() -> None:
    assert [plural(n, "chunk") for n in (0, 1, 2)] == ["chunks", "chunk", "chunks"]


def test_format_timestamp_uses_local_time_to_the_minute() -> None:
    value = datetime(2026, 11, 25, 12, 57, 41, tzinfo=timezone(timedelta(hours=2)))
    assert format_timestamp(value) == value.astimezone().strftime("%Y-%m-%d %H:%M")
    assert len(format_timestamp(value)) == 16

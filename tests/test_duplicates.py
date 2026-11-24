"""Tests for exact duplicate detection hashes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src import duplicate_detector
from src.duplicate_detector import (
    compute_content_hash,
    compute_file_hash,
    normalize_for_content_hash,
)
from src.exceptions import DocumentExtractionError

FIXTURES = Path(__file__).parent / "fixtures"


# --- File hash -------------------------------------------------------------------


def test_file_hash_is_sha256_of_bytes() -> None:
    path = FIXTURES / "sample.pdf"
    assert compute_file_hash(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_file_hash_reads_large_files_in_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(duplicate_detector, "_HASH_BLOCK_BYTES", 7)
    data = bytes(range(256)) * 3
    path = tmp_path / "data.bin"
    path.write_bytes(data)
    assert compute_file_hash(path) == hashlib.sha256(data).hexdigest()


def test_file_hash_differs_for_different_bytes(tmp_path: Path) -> None:
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"same text")
    b.write_bytes(b"same text ")
    assert compute_file_hash(a) != compute_file_hash(b)


def test_unreadable_file_raises_extraction_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentExtractionError, match="Could not read 'missing.pdf'"):
        compute_file_hash(tmp_path / "missing.pdf")


# --- Content hash ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\r\nb\rc", "a b c"),
        ("  Lead and trail  \n\n", "Lead and trail"),
        ("tabs\t\tand   spaces", "tabs and spaces"),
        ("para one\n\n\npara two", "para one para two"),
        ("non breaking", "non breaking"),
        ("Case, Punctuation! Kept?", "Case, Punctuation! Kept?"),
    ],
)
def test_normalize_for_content_hash(text: str, expected: str) -> None:
    assert normalize_for_content_hash(text) == expected


def test_normalize_applies_nfc() -> None:
    decomposed = "Café"  # "e" + combining acute accent
    assert normalize_for_content_hash(decomposed) == "Café"


def test_whitespace_only_differences_give_equal_content_hash() -> None:
    a = "Password Reset Guide\n\nUsers can reset it.\nSelect Forgot password."
    b = "Password Reset Guide   Users can reset it.\r\n\r\nSelect  Forgot\tpassword.  "
    assert compute_content_hash(a) == compute_content_hash(b)


@pytest.mark.parametrize(
    "changed",
    [
        "password reset guide users can reset it.",  # case
        "Password Reset Guide Users can reset it",  # punctuation
        "Password Reset Guide Users can reset it!",
    ],
)
def test_meaningful_differences_give_different_content_hash(changed: str) -> None:
    original = "Password Reset Guide Users can reset it."
    assert compute_content_hash(original) != compute_content_hash(changed)


def test_content_hash_is_sha256_hex() -> None:
    digest = compute_content_hash("hello world")
    assert digest == hashlib.sha256(b"hello world").hexdigest()
    assert len(digest) == 64

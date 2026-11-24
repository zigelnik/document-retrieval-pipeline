"""Tests for exact duplicate detection (hashes, match reasons, replace target)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import pytest

from src import duplicate_detector
from src.duplicate_detector import (
    DuplicateCandidate,
    MatchReason,
    classify_candidates,
    compute_content_hash,
    compute_file_hash,
    normalize_for_content_hash,
    select_replacement_target,
)
from src.exceptions import DocumentExtractionError, DuplicateDocumentError
from tests.fakes import make_stored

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


# --- Candidate classification ------------------------------------------------------


def test_classify_reports_every_matching_reason() -> None:
    doc = make_stored(source_path="/p/a.pdf", file_hash="1" * 64, content_hash="2" * 64)
    [candidate] = classify_candidates(
        [doc], source_path="/p/a.pdf", file_hash="1" * 64, content_hash="2" * 64
    )
    assert candidate.document is doc
    assert candidate.reasons == (
        MatchReason.SOURCE_PATH,
        MatchReason.FILE_HASH,
        MatchReason.CONTENT_HASH,
    )
    assert candidate.is_same_source


def test_classify_content_only_match() -> None:
    doc = make_stored(source_path="/other.docx", content_hash="2" * 64)
    [candidate] = classify_candidates(
        [doc], source_path="/p/a.pdf", file_hash="1" * 64, content_hash="2" * 64
    )
    assert candidate.reasons == (MatchReason.CONTENT_HASH,)
    assert not candidate.is_same_source


def test_classify_drops_non_matching_and_puts_same_source_first() -> None:
    hash_match = make_stored(source_path="/x.pdf", file_hash="1" * 64)
    unrelated = make_stored(source_path="/y.pdf")
    same_path = make_stored(source_path="/p/a.pdf")
    candidates = classify_candidates(
        [hash_match, unrelated, same_path],
        source_path="/p/a.pdf",
        file_hash="1" * 64,
        content_hash="2" * 64,
    )
    assert [c.document for c in candidates] == [same_path, hash_match]


# --- Replacement target --------------------------------------------------------------


def _candidate(*reasons: MatchReason, **overrides) -> DuplicateCandidate:
    return DuplicateCandidate(make_stored(**overrides), reasons)


def test_single_candidate_is_the_target() -> None:
    only = _candidate(MatchReason.CONTENT_HASH)
    assert select_replacement_target([only]) is only


def test_same_source_candidate_is_the_only_valid_target() -> None:
    same = _candidate(MatchReason.SOURCE_PATH)
    other = _candidate(MatchReason.CONTENT_HASH)
    assert select_replacement_target([same, other]) is same
    assert select_replacement_target([same, other], same.document.id) is same
    with pytest.raises(DuplicateDocumentError, match="only that document can be replaced"):
        select_replacement_target([same, other], other.document.id)


def test_ambiguous_target_requires_explicit_id() -> None:
    first = _candidate(MatchReason.FILE_HASH)
    second = _candidate(MatchReason.CONTENT_HASH)
    with pytest.raises(DuplicateDocumentError, match="--replace-id") as exc_info:
        select_replacement_target([first, second])
    assert str(first.document.id) in str(exc_info.value)
    assert select_replacement_target([first, second], second.document.id) is second


def test_requested_id_must_be_a_candidate() -> None:
    only = _candidate(MatchReason.FILE_HASH)
    with pytest.raises(DuplicateDocumentError, match="not one of the duplicate candidates"):
        select_replacement_target([only], uuid4())


def test_no_candidates_cannot_be_replaced() -> None:
    with pytest.raises(DuplicateDocumentError):
        select_replacement_target([])

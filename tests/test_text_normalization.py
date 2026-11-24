"""Tests for conservative text cleaning."""

from __future__ import annotations

import pytest

from src.text_normalization import clean_text


def test_unicode_is_normalized_to_nfc() -> None:
    decomposed = "Café"  # "e" + combining acute accent
    assert clean_text(decomposed) == "Café"


@pytest.mark.parametrize("raw", ["a\r\nb", "a\rb", "a\nb"])
def test_line_endings_are_normalized(raw: str) -> None:
    assert clean_text(raw) == "a\nb"


@pytest.mark.parametrize("separator", ["\f", "\v", " ", " ", "\x85"])
def test_vertical_separators_become_newlines(separator: str) -> None:
    assert clean_text(f"a{separator}b") == "a\nb"


def test_control_characters_and_bom_are_removed() -> None:
    assert clean_text("﻿ab\x00c\x07d\x1be\x7f") == "abcde"


def test_horizontal_whitespace_is_collapsed() -> None:
    assert clean_text("a \t  b  c d") == "a b c d"


def test_paragraph_boundaries_are_preserved_and_extra_blank_lines_collapsed() -> None:
    raw = "First line\nwrapped line\n\n\n\n  Second paragraph  \n \t \nThird"
    assert clean_text(raw) == "First line\nwrapped line\n\nSecond paragraph\n\nThird"


def test_leading_and_trailing_whitespace_is_stripped() -> None:
    assert clean_text("\n\n   text   \n\n") == "text"


@pytest.mark.parametrize("raw", ["", "   ", "\n\n\t\n", "\x00\x01"])
def test_blank_input_becomes_empty_string(raw: str) -> None:
    assert clean_text(raw) == ""


def test_content_punctuation_numbers_and_case_are_preserved() -> None:
    raw = "Page 1 of 3 - HEADER: v2.5 (draft) costs $1,200.00; see §4.2!"
    assert clean_text(raw) == raw


def test_cleaning_is_idempotent() -> None:
    raw = "  Á\r\n\r\n\r\nb\t\tc\x00  \n d  "
    once = clean_text(raw)
    assert clean_text(once) == once

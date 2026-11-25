"""Tests for conservative text cleaning and table-of-contents removal."""

from __future__ import annotations

import pytest

from src.text_normalization import clean_text, collapse_repeated_text, remove_toc_entries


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


# --- Table-of-contents removal ------------------------------------------------


_TOC_BLOCK = "1. Overview .... 2\n2. Background .... 4\n3. Results .... 9"


@pytest.mark.parametrize(
    "line",
    [
        "1. Introduction .... 3",
        "2. Background & Objectives . . . . 7",
        "3.2 Data Retention Policy ........................ 128",
        "Appendix A …… 42",
        "Appendix B ……… 43",
        "Glossary ·········· 51",
        "Summary....9",
    ],
)
def test_toc_entry_line_shapes_are_removed(line: str) -> None:
    # Two fixed entries (pages 1, 1) plus the entry under test (page >= 1).
    text = f"Body before.\nPreface .... 1\nScope .... 1\n{line}\nBody after."
    assert remove_toc_entries(text) == "Body before.\nBody after."


def test_roman_front_matter_followed_by_arabic_pages_is_removed() -> None:
    text = "Foreword ..... iv\nPreface ..... XII\n1. Introduction .... 1\n2. Scope .... 3\nBody."
    assert remove_toc_entries(text) == "Body."


@pytest.mark.parametrize(
    "line",
    [
        "Name: ..........",  # form blank: no page number
        "Wait.... what?",
        "Wait.... did it work",
        "It was fine.... mix",  # "mix" is not a front-matter numeral
        "Version 1.2.3",
        "Revenue grew 12% ... 4",  # three dots is an ellipsis, not a leader
        "See chapter 4 for details.",
    ],
)
def test_lines_that_are_not_toc_entries_are_kept(line: str) -> None:
    text = f"{_TOC_BLOCK}\n{line}\nBody after."
    assert remove_toc_entries(text) == f"{line}\nBody after."


def test_raw_layout_entries_with_wide_spacing_are_removed() -> None:
    raw = (
        "   1 .     Trends in tenure       . . . . . . . . .    3\n"
        "   2 .     Household type  .  .  .  .  .  .  .  .   .  6\n"
        "PART C        ABOUT YOUR TENANCY AGREEMENT ..............8\n"  # tab stop after label
        "7                    Other data sources ..................... 9\n"
        "   Body text."
    )
    assert remove_toc_entries(raw) == "Body text."


def test_two_column_lines_with_body_text_beside_toc_are_kept() -> None:
    # Layout extraction put a body column and a ToC column on the same lines.
    body_beside_toc = [
        "This Report presents the preliminary findings            4 .  Ethnicity  .  .  .  9",
        "from the final year of the survey.                       5 .  Economic status . . 10",
    ]
    raw = "\n".join(
        [
            "                    1 .  Trends in tenure . . . . . . . . 3",
            "                    2 .  Household type . . . . . . . . 6",
            *body_beside_toc,
            "                    3 .  Household size . . . . . . . . 7",
        ]
    )
    assert remove_toc_entries(raw) == "\n".join(body_beside_toc)


def test_fewer_than_three_candidates_are_kept() -> None:
    text = "Prices\nCoffee .... 3\nTotal .... 42"
    assert remove_toc_entries(text) == text


def test_questionnaire_answer_codes_that_restart_are_kept() -> None:
    text = (
        "Q1. Do you trade online?\nYes .......... 1\nNo .......... 2\n(Don't know) .... 3"
        "\n\nQ2. Have you exported?\nYes .......... 1\nNo .......... 2"
    )
    assert remove_toc_entries(text) == text


def test_single_question_answer_codes_one_to_k_are_kept() -> None:
    text = "Q3. Size?\nSmall .......... 1\nMedium .......... 2\nLarge .......... 3"
    assert remove_toc_entries(text) == text


def test_toc_heading_is_removed_with_its_entries() -> None:
    text = f"Annual Report\n\nTable of Contents\n{_TOC_BLOCK}\n\nOverview\n\nThe year went well."
    assert remove_toc_entries(text) == "Annual Report\n\nOverview\n\nThe year went well."


@pytest.mark.parametrize("heading", ["Contents", "CONTENTS:", "table of contents"])
def test_toc_heading_variants_are_removed_with_entries(heading: str) -> None:
    assert remove_toc_entries(f"{heading}\n{_TOC_BLOCK}\n\nBody.") == "Body."


def test_contents_heading_without_entries_is_kept() -> None:
    text = "Contents\n\nThe box contents are listed below."
    assert remove_toc_entries(text) == text


def test_toc_only_text_becomes_empty() -> None:
    assert remove_toc_entries(f"Contents\n{_TOC_BLOCK}") == ""


def test_blank_lines_left_by_removed_entries_are_collapsed() -> None:
    text = "Intro\n\nA .... 2\n\nB .... 4\n\nC .... 9\n\nBody"
    assert remove_toc_entries(text) == "Intro\n\nBody"


def test_toc_removal_is_idempotent() -> None:
    once = remove_toc_entries(f"Title\n\nContents\n{_TOC_BLOCK}\n\nBody text.")
    assert remove_toc_entries(once) == once


def test_toc_removal_of_empty_text() -> None:
    assert remove_toc_entries("") == ""


# --- Repeated-phrase collapsing -------------------------------------------------

_PHRASE = "indicates a variation in question wording from your previous survey"


def test_glued_overlay_copies_collapse_to_one() -> None:
    text = f"Ranked by difference.\n^^^^{_PHRASE * 4}\nindicates significance"
    assert collapse_repeated_text(text) == f"Ranked by difference.\n^^^^{_PHRASE}\nindicates significance"


def test_copies_stacked_on_consecutive_lines_collapse_to_one() -> None:
    line = "Strength of association with engagement:"
    text = "Intro.\n" + "\n".join([line] * 3)
    assert collapse_repeated_text(text) == f"Intro.\n{line}"


def test_several_repeated_phrases_in_one_text_are_each_collapsed() -> None:
    other = "indicates statistically significant difference from comparison"
    text = f"{_PHRASE * 3}\n{other * 4}"
    assert collapse_repeated_text(text) == f"{_PHRASE}\n{other}"


@pytest.mark.parametrize(
    "text",
    [
        f"{_PHRASE}{_PHRASE}",  # only two copies
        f"{_PHRASE} {_PHRASE} {_PHRASE}",  # space-separated: identical table cells
        "Material Polyester powder coat Polyester powder coat Polyester powder coat",
        "Ø40 or “Plug-in LNB” Ø40 or “Plug-in LNB” Ø40 or “Plug-in LNB”",
        "Yes .................................................................. 1",
        "Age Yrs Old Yrs Old Yrs Old Yrs Old Yrs Old Yrs Old",
        "No No No No No No No No No No No No No No No No No No No No No No",
        "Short textShort textShort text",  # phrase under 20 characters
    ],
)
def test_text_that_is_not_an_overlay_glitch_is_kept(text: str) -> None:
    assert collapse_repeated_text(text) == text


def test_repeated_phrase_collapse_is_idempotent() -> None:
    once = collapse_repeated_text(f"Title\n{_PHRASE * 5}\nBody.")
    assert collapse_repeated_text(once) == once

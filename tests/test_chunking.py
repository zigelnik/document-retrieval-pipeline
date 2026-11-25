"""Tests for the overlap, sentence, and paragraph chunking strategies."""

from __future__ import annotations

import random
import textwrap
from pathlib import Path

import pytest

from src.chunking import (
    MIN_CHUNK_CHARS,
    MIN_PAGE_FRAGMENT_CHARS,
    SPLIT_STRATEGIES,
    chunk_document,
    split_paragraphs,
    split_sentences,
    split_text,
    validate_chunk_settings,
)
from src.exceptions import ChunkingValidationError
from src.extractors import extract_document
from src.models import ExtractedDocument, TextSegment

FIXTURES = Path(__file__).parent / "fixtures"

_WORDS = (
    "account password reset login network printer laptop policy support ticket "
    "server backup email security update client access request device report"
).split()


def make_corpus(paragraphs: int = 120, seed: int = 7) -> str:
    """Deterministic synthetic text: wrapped paragraphs of varied sentences."""
    rng = random.Random(seed)
    blocks = []
    for _ in range(paragraphs):
        sentences = []
        for _ in range(rng.randint(1, 6)):
            words = [rng.choice(_WORDS) for _ in range(rng.randint(4, 18))]
            sentences.append(" ".join(words).capitalize() + rng.choice([".", ".", "?", "!"]))
        # Simulate wrapped lines inside a paragraph.
        blocks.append(textwrap.fill(" ".join(sentences), width=70))
    return "\n\n".join(blocks)


CORPUS = make_corpus()


def make_corpus_with_headings(sections: int = 40, seed: int = 11) -> str:
    """Corpus where every section starts with an unpunctuated heading line."""
    rng = random.Random(seed)
    blocks = []
    for number in range(1, sections + 1):
        blocks.append(f"Section {number} {rng.choice(_WORDS).capitalize()} Overview")
        blocks.append(make_corpus(paragraphs=rng.randint(1, 3), seed=seed + number))
    return "\n\n".join(blocks)


HEADED_CORPUS = make_corpus_with_headings()


def assert_valid_chunks(text: str, spans: list[tuple[int, int]], chunk_size: int) -> None:
    """Invariants every strategy must satisfy."""
    assert spans, "expected at least one chunk"
    for start, end in spans:
        assert 0 <= start < end <= len(text)
        chunk = text[start:end]
        assert chunk.strip() == chunk and chunk, "chunks are non-empty and trimmed"
        assert len(chunk) <= chunk_size
    starts = [s for s, _ in spans]
    ends = [e for _, e in spans]
    assert starts == sorted(starts) and len(set(starts)) == len(starts), "ordered"
    assert ends == sorted(ends) and len(set(ends)) == len(ends), "ordered"
    covered = [False] * len(text)
    for start, end in spans:
        for index in range(start, end):
            covered[index] = True
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not missing, f"text lost at offsets {missing[:5]}"


def assert_word_boundaries(text: str, spans: list[tuple[int, int]]) -> None:
    for start, end in spans:
        assert start == 0 or text[start - 1].isspace(), f"chunk starts mid-word at {start}"
        assert end == len(text) or text[end].isspace(), f"chunk ends mid-word at {end}"


def assert_aligned_to_units(
    text: str, spans: list[tuple[int, int]], units: list[tuple[int, int]], chunk_size: int
) -> None:
    """Every chunk starts at a unit start and ends at a unit end.

    The only exception is the word-boundary fallback inside a unit that is
    itself longer than ``chunk_size``.
    """
    unit_starts = {s for s, _ in units}
    unit_ends = {e for _, e in units}
    oversized = [(s, e) for s, e in units if e - s > chunk_size]
    for start, end in spans:
        if any(us <= start and end <= ue for us, ue in oversized):
            continue
        assert start in unit_starts, f"chunk starts mid-unit: {text[start:start + 40]!r}"
        assert end in unit_ends, f"chunk ends mid-unit: {text[max(end - 40, 0):end]!r}"


def paragraph_units(text: str, chunk_size: int) -> list[tuple[int, int]]:
    """Expected packing units: paragraphs, oversized ones expanded to sentences."""
    units: list[tuple[int, int]] = []
    for start, end in split_paragraphs(text):
        if end - start <= chunk_size:
            units.append((start, end))
        else:
            units.extend(
                (start + s, start + e) for s, e in split_sentences(text[start:end])
            )
    return units


def packing_units(text: str, strategy: str, chunk_size: int) -> list[tuple[int, int]]:
    if strategy == "sentence":
        return split_sentences(text)
    return paragraph_units(text, chunk_size)


# --- Validation --------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["", "fixed", "Paragraph", "semantic"])
def test_invalid_strategy_lists_valid_choices(strategy: str) -> None:
    with pytest.raises(ChunkingValidationError, match="overlap, sentence, paragraph"):
        validate_chunk_settings(strategy, 1000)


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, "1000", None, True])
def test_chunk_size_must_be_positive_integer(chunk_size: object) -> None:
    with pytest.raises(ChunkingValidationError, match="chunk_size must be a positive integer"):
        validate_chunk_settings("paragraph", chunk_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("overlap", [-1, 2.0, "10", None, False])
def test_overlap_must_be_non_negative_integer(overlap: object) -> None:
    with pytest.raises(ChunkingValidationError, match="overlap must be a non-negative"):
        validate_chunk_settings("overlap", 1000, overlap)  # type: ignore[arg-type]


@pytest.mark.parametrize("overlap", [1000, 1500])
def test_overlap_must_be_smaller_than_chunk_size(overlap: int) -> None:
    with pytest.raises(ChunkingValidationError, match="must be smaller than chunk_size"):
        validate_chunk_settings("overlap", 1000, overlap)


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_overlap_is_rejected_for_non_overlap_strategies(strategy: str) -> None:
    with pytest.raises(ChunkingValidationError, match="applies only to the 'overlap'"):
        validate_chunk_settings(strategy, 1000, 200)


@pytest.mark.parametrize(
    ("strategy", "chunk_size", "overlap"),
    [("overlap", 1000, 200), ("overlap", 1000, 0), ("overlap", 1, 0), ("overlap", 1000, 999),
     ("sentence", 1000, 0), ("paragraph", 1, 0)],
)
def test_valid_settings_are_accepted(strategy: str, chunk_size: int, overlap: int) -> None:
    validate_chunk_settings(strategy, chunk_size, overlap)


def test_split_text_validates_before_chunking() -> None:
    with pytest.raises(ChunkingValidationError):
        split_text("some text", "overlap", 100, 100)


# --- Invariants across all strategies ----------------------------------------


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
@pytest.mark.parametrize("chunk_size", [80, 300, 1000])
def test_all_strategies_produce_valid_ordered_chunks(strategy: str, chunk_size: int) -> None:
    overlap = chunk_size // 5 if strategy == "overlap" else 0
    spans = split_text(CORPUS, strategy, chunk_size, overlap)
    assert_valid_chunks(CORPUS, spans, chunk_size)
    assert_word_boundaries(CORPUS, spans)


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
@pytest.mark.parametrize("corpus", [CORPUS, HEADED_CORPUS], ids=["plain", "headed"])
@pytest.mark.parametrize("chunk_size", [80, 300, 1000])
def test_sentence_and_paragraph_chunks_align_to_unit_boundaries(
    strategy: str, corpus: str, chunk_size: int
) -> None:
    spans = split_text(corpus, strategy, chunk_size)
    assert_valid_chunks(corpus, spans, chunk_size)
    assert_aligned_to_units(corpus, spans, packing_units(corpus, strategy, chunk_size), chunk_size)


@pytest.mark.parametrize("chunk_size", [80, 300])
def test_paragraph_chunks_end_at_paragraph_ends_unless_paragraph_is_oversized(
    chunk_size: int,
) -> None:
    paragraphs = split_paragraphs(CORPUS)
    paragraph_ends = {e for _, e in paragraphs}
    oversized = [(s, e) for s, e in paragraphs if e - s > chunk_size]
    for start, end in split_text(CORPUS, "paragraph", chunk_size):
        if end not in paragraph_ends:
            assert any(s <= end <= e for s, e in oversized), CORPUS[start:end][-40:]


@pytest.mark.parametrize("chunk_size", [300, 1000])
def test_sentence_chunks_end_with_sentence_punctuation(chunk_size: int) -> None:
    for start, end in split_text(CORPUS, "sentence", chunk_size):
        assert CORPUS[end - 1] in ".?!", repr(CORPUS[start:end][-40:])


def test_sentence_strategy_can_end_mid_paragraph_while_paragraph_strategy_does_not() -> None:
    sentence_spans = split_text(CORPUS, "sentence", 300)
    paragraph_spans = split_text(CORPUS, "paragraph", 300)
    assert sentence_spans != paragraph_spans
    paragraph_ends = {e for _, e in split_paragraphs(CORPUS)}
    assert any(e not in paragraph_ends for _, e in sentence_spans)


def test_oversized_paragraph_splits_at_sentences_before_words() -> None:
    paragraph = (
        "The first sentence of a long paragraph is here. "
        "The second sentence follows it closely. "
        "The third sentence closes the paragraph."
    )
    text = f"Heading\n\n{paragraph}"
    chunks = [text[s:e] for s, e in split_text(text, "paragraph", 70)]
    assert chunks == [
        "Heading\n\nThe first sentence of a long paragraph is here.",
        "The second sentence follows it closely.",
        "The third sentence closes the paragraph.",
    ]


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
@pytest.mark.parametrize("chunk_size", [120, 300, 1000])
def test_headings_are_not_left_dangling_at_chunk_end(strategy: str, chunk_size: int) -> None:
    units = packing_units(HEADED_CORPUS, strategy, chunk_size)
    index_by_end = {e: i for i, (_, e) in enumerate(units)}
    spans = split_text(HEADED_CORPUS, strategy, chunk_size)
    for start, end in spans[:-1]:
        i = index_by_end[end] if end in index_by_end else None
        if i is None or units[i][0] == start:
            continue  # fallback piece, or the heading is the whole chunk
        if HEADED_CORPUS[units[i][0]:units[i][1]].startswith("Section "):
            heading_start = units[i][0]
            next_end = units[i + 1][1]
            assert next_end - heading_start > chunk_size, (
                "heading left at chunk end although it fits with the next unit"
            )


def test_heading_is_carried_to_the_next_chunk() -> None:
    text = (
        "Intro sentence number one. Intro sentence number two.\n\n"
        "Section Two\n\n"
        "Body of the second section."
    )
    for strategy in ("sentence", "paragraph"):
        chunks = [text[s:e] for s, e in split_text(text, strategy, 70)]
        assert chunks == [
            "Intro sentence number one. Intro sentence number two.",
            "Section Two\n\nBody of the second section.",
        ], strategy


def test_heading_stays_when_it_cannot_fit_with_the_next_unit() -> None:
    text = "Intro text here.\n\nShort Heading\n\n" + "Body text that is long. " * 3
    chunks = [text[s:e] for s, e in split_text(text.strip(), "paragraph", 72)]
    # Heading + 71-char body exceeds 72, so carrying it would not help.
    assert chunks[0] == "Intro text here.\n\nShort Heading"


def test_lead_in_with_colon_is_carried_forward() -> None:
    text = "Some earlier context sentence.\n\nSteps:\n\nOpen the client and sign in."
    chunks = [text[s:e] for s, e in split_text(text, "paragraph", 45)]
    assert chunks == ["Some earlier context sentence.", "Steps:\n\nOpen the client and sign in."]


def test_corpus_produces_several_hundred_chunks() -> None:
    total = sum(len(split_text(CORPUS, s, 200, 40 if s == "overlap" else 0))
                for s in SPLIT_STRATEGIES)
    assert total >= 300


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
@pytest.mark.parametrize("text", ["", "   ", "\n\n\t"])
def test_blank_text_produces_no_chunks(strategy: str, text: str) -> None:
    assert split_text(text, strategy, 100) == []


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
def test_text_shorter_than_chunk_size_is_one_chunk(strategy: str) -> None:
    text = "  A short note. It has two sentences.  "
    assert split_text(text, strategy, 1000) == [(2, len(text) - 2)]


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
def test_chunking_is_deterministic(strategy: str) -> None:
    overlap = 50 if strategy == "overlap" else 0
    assert split_text(CORPUS, strategy, 250, overlap) == split_text(CORPUS, strategy, 250, overlap)


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
def test_token_longer_than_chunk_size_is_hard_split(strategy: str) -> None:
    text = "start " + "x" * 250 + " end."
    spans = split_text(text, strategy, 100)
    assert_valid_chunks(text, spans, 100)
    assert max(e - s for s, e in spans) == 100


# --- overlap -------------------------------------------------------------------


def test_overlap_consecutive_chunks_share_at_most_overlap_characters() -> None:
    spans = split_text(CORPUS, "overlap", 300, 60)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        shared = prev_end - next_start
        assert 0 < shared <= 60


def test_overlap_zero_produces_non_overlapping_chunks() -> None:
    spans = split_text(CORPUS, "overlap", 300, 0)
    assert all(nxt[0] >= prev[1] for prev, nxt in zip(spans, spans[1:]))


def test_overlap_windows_fill_close_to_chunk_size() -> None:
    spans = split_text(CORPUS, "overlap", 300, 60)
    longest_word = max(len(w) for w in _WORDS) + 1  # plus trailing punctuation
    for start, end in spans[:-1]:
        assert end - start >= 300 - longest_word - 1


def test_overlap_known_example() -> None:
    text = "one two three four five six seven eight nine ten"
    assert [text[s:e] for s, e in split_text(text, "overlap", 20, 8)] == [
        "one two three four",
        "four five six seven",
        "seven eight nine ten",
    ]


def test_overlap_hard_split_long_token_keeps_overlap() -> None:
    text = "a" * 250
    assert split_text(text, "overlap", 100, 20) == [(0, 100), (80, 180), (160, 250)]


def test_overlap_last_chunk_is_not_a_redundant_tail() -> None:
    text = "alpha beta gamma delta"
    assert split_text(text, "overlap", 1000, 999) == [(0, len(text))]


# --- sentence ------------------------------------------------------------------


def sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in split_sentences(text)]


def test_sentence_split_basic_punctuation() -> None:
    assert sentences("It failed. Why? Restart it! Done") == [
        "It failed.", "Why?", "Restart it!", "Done",
    ]


def test_sentence_split_keeps_abbreviations_decimals_and_initials() -> None:
    text = (
        "Dr. Smith approved version 2.5 of the plan on Jan. 3 at 10 a.m. today. "
        "J. R. Doe disagreed, e.g. about the U.S. rollout. See example.com for details."
    )
    assert sentences(text) == [
        "Dr. Smith approved version 2.5 of the plan on Jan. 3 at 10 a.m. today.",
        "J. R. Doe disagreed, e.g. about the U.S. rollout.",
        "See example.com for details.",
    ]


def test_sentence_split_does_not_split_before_lowercase() -> None:
    assert sentences("Use the approx. value. Then stop.") == [
        "Use the approx. value.", "Then stop.",
    ]
    assert sentences("Costs rose by 5 p.c. in total. Next year too.") == [
        "Costs rose by 5 p.c. in total.", "Next year too.",
    ]


def test_sentence_split_handles_quotes_brackets_and_ellipsis() -> None:
    text = 'He said "it works." Then he left (finally.) Wait… It broke.'
    assert sentences(text) == [
        'He said "it works."', "Then he left (finally.)", "Wait…", "It broke.",
    ]


def test_sentence_split_numbered_list_markers_are_not_sentences() -> None:
    text = "Steps:\n1. Open the client.\n2. Sign in."
    assert sentences(text) == ["Steps:\n1. Open the client.", "2. Sign in."]


def test_sentence_split_paragraph_break_ends_sentence_but_wrapped_line_does_not() -> None:
    text = "A heading without punctuation\n\nThis sentence is\nwrapped across lines. Next."
    assert sentences(text) == [
        "A heading without punctuation",
        "This sentence is\nwrapped across lines.",
        "Next.",
    ]


def test_sentence_split_works_for_uncased_scripts() -> None:
    assert sentences("שלום עולם. מה שלומך?") == [
        "שלום עולם.",
        "מה שלומך?",
    ]


def test_sentence_chunks_pack_whole_sentences() -> None:
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = [text[s:e] for s, e in split_text(text, "sentence", 45)]
    assert chunks == [
        "First sentence here. Second sentence here.",
        "Third sentence here.",
    ]


def test_oversized_sentence_falls_back_to_word_boundaries() -> None:
    long_sentence = "Long " + " ".join(["word"] * 80) + "."
    text = f"Short one. {long_sentence} Short two."
    spans = split_text(text, "sentence", 100)
    assert_valid_chunks(text, spans, 100)
    assert_word_boundaries(text, spans)
    chunks = [text[s:e] for s, e in spans]
    assert chunks[0] == "Short one."
    assert chunks[-1] == "Short two."
    assert len(chunks) > 3


# --- paragraph -----------------------------------------------------------------


def test_paragraphs_split_on_blank_lines_not_wrapped_lines() -> None:
    text = "First para line one\nline two\n\nSecond para\n \t \nThird"
    assert [text[s:e] for s, e in split_paragraphs(text)] == [
        "First para line one\nline two", "Second para", "Third",
    ]


def test_paragraph_chunks_pack_whole_paragraphs() -> None:
    paragraphs = ["Alpha paragraph text.", "Beta paragraph text.", "Gamma paragraph text."]
    text = "\n\n".join(paragraphs)
    chunks = [text[s:e] for s, e in split_text(text, "paragraph", 50)]
    assert chunks == [paragraphs[0] + "\n\n" + paragraphs[1], paragraphs[2]]


def test_oversized_paragraph_falls_back_to_word_boundaries() -> None:
    big = " ".join(f"token{i}" for i in range(60))
    text = f"Intro.\n\n{big}\n\nOutro."
    spans = split_text(text, "paragraph", 120)
    assert_valid_chunks(text, spans, 120)
    assert_word_boundaries(text, spans)
    chunks = [text[s:e] for s, e in spans]
    assert chunks[0] == "Intro."
    assert chunks[-1] == "Outro."
    assert all("\n\n" not in c for c in chunks[1:-1])


# --- chunk_document / provenance ---------------------------------------------


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
def test_chunk_document_indexes_and_slices(strategy: str) -> None:
    document = extract_document(FIXTURES / "sample.pdf")
    overlap = 30 if strategy == "overlap" else 0
    chunks = chunk_document(document, strategy, 150, overlap)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start_char : chunk.end_char]
        assert 0 < len(chunk.text) <= 150


@pytest.mark.parametrize("strategy", SPLIT_STRATEGIES)
def test_pdf_chunks_record_starting_page(strategy: str) -> None:
    document = extract_document(FIXTURES / "sample.pdf")
    overlap = 30 if strategy == "overlap" else 0
    chunks = chunk_document(document, strategy, 150, overlap)

    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    for chunk in chunks:
        if "VPN Troubleshooting" in chunk.text and chunk.text.startswith("VPN"):
            assert chunk.page_number == 2
        if chunk.text.startswith("Password Reset"):
            assert chunk.page_number == 1


def test_sample_pdf_sentence_chunks_keep_section_heading_with_its_content() -> None:
    document = extract_document(FIXTURES / "sample.pdf")
    chunks = chunk_document(document, "sentence", 160)

    assert [c.text[-1] for c in chunks] == [".", ".", ".", "."]
    assert not any(c.text.endswith("VPN Troubleshooting") for c in chunks)
    vpn = next(c for c in chunks if "VPN Troubleshooting" in c.text)
    assert vpn.text.startswith("VPN Troubleshooting\n\nIf the VPN connection fails")
    assert vpn.page_number == 2


def test_sample_pdf_paragraph_chunks_keep_section_heading_with_its_content() -> None:
    document = extract_document(FIXTURES / "sample.pdf")
    chunks = chunk_document(document, "paragraph", 170)

    assert not any(c.text.endswith("VPN Troubleshooting") for c in chunks)
    assert chunks[-1].text.startswith("VPN Troubleshooting\n\nIf the VPN connection fails")
    assert chunks[-1].page_number == 2


def test_chunk_spanning_a_page_break_gets_the_page_where_it_begins() -> None:
    document = ExtractedDocument(
        source_path=Path("synthetic.pdf"),
        file_type="pdf",
        segments=(TextSegment("End of page three.", 3), TextSegment("Start of page four.", 4)),
    )
    chunks = chunk_document(document, "paragraph", 1000)
    assert len(chunks) == 1
    assert chunks[0].page_number == 3


def test_docx_chunks_have_no_page_number() -> None:
    document = extract_document(FIXTURES / "table_sample.docx")
    chunks = chunk_document(document, "paragraph", 60)
    assert len(chunks) > 1
    assert all(c.page_number is None for c in chunks)


# --- short fragments -------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_oversized_unit_tail_is_balanced_instead_of_a_fragment(strategy: str) -> None:
    # 41 five-letter words = 245 chars: plain windows of 100 would leave a ~45-char tail.
    long_sentence = " ".join(["alpha"] * 40) + " end."
    text = f"Intro paragraph.\n\n{long_sentence}\n\nOutro paragraph."
    spans = split_text(text, strategy, 100)
    assert_valid_chunks(text, spans, 100)
    assert_word_boundaries(text, spans)
    pieces = [text[s:e] for s, e in spans][1:-1]  # the oversized sentence's pieces
    assert "".join(p.replace(" ", "") for p in pieces) == long_sentence.replace(" ", "")
    assert len(pieces[-1]) >= MIN_CHUNK_CHARS // 2
    assert abs(len(pieces[-1]) - len(pieces[-2])) <= 6  # split evenly


def test_tail_that_is_long_enough_is_not_rebalanced() -> None:
    long_sentence = " ".join(["alpha"] * 30) + " end."  # 184 chars: windows 95 + 88
    spans = split_text(long_sentence, "sentence", 100)
    assert [e - s for s, e in spans] == [95, 88]


def _page_document(*pages: str) -> ExtractedDocument:
    return ExtractedDocument(
        source_path=Path("synthetic.pdf"),
        file_type="pdf",
        segments=tuple(TextSegment(text, n) for n, text in enumerate(pages, start=1)),
    )


# 998 chars: one paragraph that leaves no room in a 1000-char chunk for a
# neighbouring paragraph, so a short page between two of these stands alone.
_FULL_PAGE = ("lorem " * 166).strip() + " ab"


def test_short_whole_page_fragment_is_dropped_and_indexes_stay_contiguous() -> None:
    document = _page_document(_FULL_PAGE, "Page 1 of 2", _FULL_PAGE)

    chunks = chunk_document(document, "paragraph", 1000)

    assert [c.text for c in chunks] == [_FULL_PAGE, _FULL_PAGE]
    assert [c.index for c in chunks] == [0, 1]
    assert [c.page_number for c in chunks] == [1, 3]


def test_whole_page_chunk_of_fifty_chars_or_more_is_kept() -> None:
    divider = "Appendix B: Survey questionnaire and coding frames"
    assert len(divider) == MIN_PAGE_FRAGMENT_CHARS
    document = _page_document(_FULL_PAGE, divider, _FULL_PAGE)
    assert divider in [c.text for c in chunk_document(document, "paragraph", 1000)]


def test_short_fragment_that_is_only_part_of_a_page_is_kept() -> None:
    document = _page_document(_FULL_PAGE + "\n\n7", _FULL_PAGE)
    assert "7" in [c.text for c in chunk_document(document, "paragraph", 1000)]


def test_only_chunk_of_a_document_is_never_dropped() -> None:
    chunks = chunk_document(_page_document("Page 1 of 1"), "paragraph", 1000)
    assert [c.text for c in chunks] == ["Page 1 of 1"]


def test_segment_bounds_locate_each_page_in_the_full_text() -> None:
    document = _page_document("First page.", "Second page.")
    start, end = document.segment_bounds_at(document.text.index("Second"))
    assert document.text[start:end] == "Second page."
    assert document.segment_bounds_at(0) == (0, len("First page."))

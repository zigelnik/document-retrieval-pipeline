"""Tests for PDF and DOCX extraction and input validation."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter

from src import extractors
from src.exceptions import (
    DocumentExtractionError,
    NoExtractableTextError,
    SourceFileNotFoundError,
    UnsupportedFileTypeError,
)
from src.extractors import extract_document, validate_source_file

FIXTURES = Path(__file__).parent / "fixtures"


# --- Input validation --------------------------------------------------------


@pytest.mark.parametrize("name", ["notes.txt", "slides.pptx", "legacy.doc", "README"])
def test_unsupported_extension_is_rejected_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    path = tmp_path / name
    path.write_text("some text", encoding="utf-8")

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("extraction attempted for an unsupported file")

    monkeypatch.setattr(extractors, "PdfReader", must_not_be_called)
    monkeypatch.setattr(extractors, "Document", must_not_be_called)

    with pytest.raises(UnsupportedFileTypeError, match=r"Supported types: \.pdf, \.docx"):
        extract_document(path)


def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(SourceFileNotFoundError, match="File not found"):
        extract_document(tmp_path / "missing.pdf")


def test_directory_with_supported_suffix_raises_not_found(tmp_path: Path) -> None:
    folder = tmp_path / "folder.pdf"
    folder.mkdir()
    with pytest.raises(SourceFileNotFoundError):
        validate_source_file(folder)


def test_extension_check_is_case_insensitive(tmp_path: Path) -> None:
    upper = tmp_path / "SAMPLE.PDF"
    upper.write_bytes((FIXTURES / "sample.pdf").read_bytes())
    assert extract_document(upper).file_type == "pdf"


def test_validate_source_file_returns_absolute_path() -> None:
    relative = Path("tests/fixtures/sample.docx")
    assert validate_source_file(relative).is_absolute()


# --- PDF ---------------------------------------------------------------------


def test_pdf_text_is_extracted_page_by_page() -> None:
    document = extract_document(FIXTURES / "sample.pdf")

    assert document.file_type == "pdf"
    assert document.source_path.is_absolute()
    assert [s.page_number for s in document.segments] == [1, 2]
    assert document.segments[0].text.startswith("Password Reset Guide")
    assert "Forgot password" in document.segments[0].text
    assert document.segments[1].text.startswith("VPN Troubleshooting")
    assert document.text.index("Password Reset") < document.text.index("VPN")


def test_pdf_paragraph_gaps_are_kept_and_wrapped_lines_are_not_split() -> None:
    page_one = extract_document(FIXTURES / "sample.pdf").segments[0].text
    paragraphs = page_one.split("\n\n")
    assert paragraphs[0] == "Password Reset Guide"
    assert paragraphs[1].count("\n") == 1  # two wrapped lines, one paragraph
    assert len(paragraphs) == 3


def test_pdf_with_no_text_raises_no_extractable_text_mentioning_ocr() -> None:
    with pytest.raises(NoExtractableTextError, match="OCR is not supported"):
        extract_document(FIXTURES / "empty.pdf")


def test_pdf_blank_pages_are_skipped_but_page_numbers_kept(tmp_path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    for page in PdfReader(FIXTURES / "sample.pdf").pages:
        writer.add_page(page)
    path = tmp_path / "leading_blank.pdf"
    with path.open("wb") as fh:
        writer.write(fh)

    assert [s.page_number for s in extract_document(path).segments] == [2, 3]


@pytest.mark.parametrize(
    "content",
    [b"", b"this is not a pdf", b"%PDF-1.4\n1 0 obj << /Type /Catalog >>\ngarbage"],
    ids=["zero-bytes", "plain-text", "truncated"],
)
def test_corrupt_pdf_raises_extraction_error_not_empty_error(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(content)
    with pytest.raises(DocumentExtractionError, match="corrupt or unreadable"):
        extract_document(path)


def test_password_protected_pdf_raises_extraction_error(tmp_path: Path) -> None:
    writer = PdfWriter(clone_from=FIXTURES / "sample.pdf")
    writer.encrypt(user_password="secret", algorithm="RC4-128")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as fh:
        writer.write(fh)

    with pytest.raises(DocumentExtractionError, match="password-protected"):
        extract_document(path)


def test_pdf_layout_failure_falls_back_to_plain_extraction() -> None:
    class FlakyPage:
        def extract_text(self, extraction_mode: str = "plain") -> str:
            if extraction_mode == "layout":
                raise ValueError("unsupported layout")
            return "plain text"

    assert extractors._extract_pdf_page_text(FlakyPage()) == "plain text"


# --- DOCX --------------------------------------------------------------------


def test_docx_paragraphs_are_extracted_in_order() -> None:
    document = extract_document(FIXTURES / "sample.docx")

    assert document.file_type == "docx"
    assert len(document.segments) == 1
    assert document.segments[0].page_number is None
    assert document.text.split("\n\n") == [
        "Onboarding Handbook",
        "Welcome to the team. New employees receive a laptop on their first day.",
        "The IT help desk is open Monday to Friday. Call extension 4400 for help.",
    ]


def test_docx_tables_are_included_in_body_order() -> None:
    text = extract_document(FIXTURES / "table_sample.docx").text

    assert "Device | Operating system | Support level" in text
    assert "Laptop | Windows 11 | Full" in text
    assert "Phone | Android 14 | Email only" in text
    assert (
        text.index("Supported devices")
        < text.index("Laptop | Windows 11")
        < text.index("Contact the help desk")
    )


def test_docx_merged_cells_are_emitted_once(tmp_path: Path) -> None:
    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    merged = table.cell(0, 0).merge(table.cell(0, 2))
    merged.text = "Quarterly summary"
    for cell, value in zip(table.rows[1].cells, ["Q1", "Q2", "Q3"]):
        cell.text = value
    path = tmp_path / "merged.docx"
    doc.save(str(path))

    text = extract_document(path).text
    assert text.count("Quarterly summary") == 1
    assert "Q1 | Q2 | Q3" in text


def test_docx_nested_table_text_is_included(tmp_path: Path) -> None:
    doc = Document()
    outer = doc.add_table(rows=1, cols=2)
    outer.cell(0, 0).text = "Outer cell"
    inner = outer.cell(0, 1).add_table(rows=1, cols=1)
    inner.cell(0, 0).text = "Inner value"
    path = tmp_path / "nested.docx"
    doc.save(str(path))

    text = extract_document(path).text
    assert "Outer cell" in text
    assert "Inner value" in text


def test_docx_without_text_raises_no_extractable_text(tmp_path: Path) -> None:
    doc = Document()
    doc.add_paragraph("")
    doc.add_paragraph("   ")
    path = tmp_path / "blank.docx"
    doc.save(str(path))

    with pytest.raises(NoExtractableTextError, match="no extractable text"):
        extract_document(path)


def test_corrupt_docx_raises_extraction_error(tmp_path: Path) -> None:
    not_a_zip = tmp_path / "broken.docx"
    not_a_zip.write_bytes(b"definitely not a zip archive")

    wrong_zip = tmp_path / "wrong.docx"
    with zipfile.ZipFile(wrong_zip, "w") as archive:
        archive.writestr("hello.txt", "not a Word document")

    for path in (not_a_zip, wrong_zip):
        with pytest.raises(DocumentExtractionError, match="corrupt or unreadable"):
            extract_document(path)

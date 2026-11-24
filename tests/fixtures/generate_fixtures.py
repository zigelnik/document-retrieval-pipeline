"""Regenerate the synthetic test fixtures in this directory.

Usage (from the project root):
    python tests/fixtures/generate_fixtures.py

All content is synthetic. PDFs are written by hand (pypdf cannot add text),
using one built-in Helvetica font and one text line per ``Tj`` operator.
An empty string in a page's line list produces a vertical gap, which pypdf
extracts as a blank line (a paragraph boundary).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from pypdf import PdfWriter

FIXTURES_DIR = Path(__file__).resolve().parent

SAMPLE_PDF_PAGES: list[list[str]] = [
    [
        "Password Reset Guide",
        "",
        "Users who forget their password can reset it from the login page.",
        "Select Forgot password and follow the emailed link within 30 minutes.",
        "",
        "Accounts are locked after 5 failed attempts. Dr. Smith approved this",
        "policy in version 2.5 of the security standard.",
    ],
    [
        "VPN Troubleshooting",
        "",
        "If the VPN connection fails, confirm that the client is up to date.",
        "Restart the client and try again. Contact the help desk if it still fails.",
    ],
]


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_text_pdf(pages: list[list[str]]) -> bytes:
    """Return the bytes of a minimal PDF with one text line per list entry."""
    objects: list[bytes] = []  # objects[i] is object number i + 1

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = add(b"")  # placeholder, filled in below
    page_ids: list[int] = []
    for lines in pages:
        ops = ["BT", "/F1 12 Tf", "72 760 Td"]
        for line in lines:
            if line:
                ops.append(f"({_pdf_escape(line)}) Tj")
            ops.append("0 -16 Td")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content_id = add(
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
        )
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_offset = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += (
        b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, catalog_id, xref_offset)
    )
    return bytes(out)


def write_sample_pdf(path: Path) -> None:
    path.write_bytes(build_text_pdf(SAMPLE_PDF_PAGES))


def write_empty_pdf(path: Path) -> None:
    """A PDF whose only page has no text (stands in for a scanned PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as fh:
        writer.write(fh)


def write_sample_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Onboarding Handbook", level=1)
    doc.add_paragraph(
        "Welcome to the team. New employees receive a laptop on their first day."
    )
    doc.add_paragraph("")  # empty spacing paragraph
    doc.add_paragraph(
        "The IT help desk is open Monday to Friday. Call extension 4400 for help."
    )
    doc.save(str(path))


def write_table_docx(path: Path) -> None:
    doc = Document()
    doc.add_paragraph("Supported devices are listed below.")
    table = doc.add_table(rows=3, cols=3)
    rows = [
        ("Device", "Operating system", "Support level"),
        ("Laptop", "Windows 11", "Full"),
        ("Phone", "Android 14", "Email only"),
    ]
    for row, values in zip(table.rows, rows):
        for cell, value in zip(row.cells, values):
            cell.text = value
    doc.add_paragraph("Contact the help desk for unlisted devices.")
    doc.save(str(path))


def main() -> None:
    write_sample_pdf(FIXTURES_DIR / "sample.pdf")
    write_empty_pdf(FIXTURES_DIR / "empty.pdf")
    write_sample_docx(FIXTURES_DIR / "sample.docx")
    write_table_docx(FIXTURES_DIR / "table_sample.docx")
    print(f"Fixtures written to {FIXTURES_DIR}")


if __name__ == "__main__":
    main()

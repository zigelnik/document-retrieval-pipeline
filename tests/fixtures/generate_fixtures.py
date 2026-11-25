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
SEARCH_CORPUS_DIR = FIXTURES_DIR / "search_corpus"

# Known-answer search corpus (Milestone 4): four short synthetic policy
# documents with distinct topics, plus deliberate near-confusers (two
# different "allowance"/"receipts" sections). Each section (heading plus
# paragraph) becomes exactly one chunk with ``--strategy paragraph
# --chunk-size 200``, 12 chunks in total. The expected answers live in
# tests/test_search_live.py.
SEARCH_CORPUS_PDF_NAME = "it_security_policy.pdf"
SEARCH_CORPUS_PDF_PAGES: list[list[str]] = [
    [
        "Password Policy",
        "",
        "Passwords must be at least 14 characters long and are changed every",
        "180 days. Reusing any of the last ten passwords is not allowed.",
        "",
        "Account Lockout",
        "",
        "After five failed sign-in attempts the account is locked for 15 minutes.",
        "The service desk can unlock it sooner after verifying your identity.",
        "",
        "Multi-factor Authentication",
        "",
        "All remote sign-ins require a one-time code from the authenticator app.",
        "Report a lost phone so the old device can be removed from your account.",
    ],
]

SEARCH_CORPUS_DOCX: dict[str, list[tuple[str, str]]] = {
    "remote_work_guide.docx": [
        (
            "Working from Home",
            "Employees may work remotely up to three days per week with manager "
            "approval. Core collaboration hours are 10:00 to 15:00.",
        ),
        (
            "Home Office Equipment",
            "A one-time allowance of 400 euros covers a monitor, keyboard, and chair. "
            "Submit the receipts within 60 days of purchase.",
        ),
        (
            "Connecting Securely",
            "Always start the VPN client before opening internal systems. If the VPN "
            "tunnel drops repeatedly, switch from Wi-Fi to a wired connection and "
            "reinstall the client.",
        ),
    ],
    "travel_expense_policy.docx": [
        (
            "Booking Travel",
            "Book flights and hotels through the travel portal at least 14 days in "
            "advance. Economy class is required for flights under six hours.",
        ),
        (
            "Meal Allowance",
            "A daily meal allowance of 45 euros applies on travel days. Alcohol is "
            "never reimbursed.",
        ),
        (
            "Claiming Expenses",
            "Upload itemized receipts to the expense system within 30 days of "
            "returning from a trip. Approved claims are paid with the next monthly salary.",
        ),
    ],
    "office_facilities.docx": [
        (
            "Building Access",
            "Employee badges open the main entrance from 06:00 to 22:00. Visitors must "
            "be registered at reception and accompanied at all times.",
        ),
        (
            "Parking",
            "Parking spaces are assigned by lottery each quarter. Electric vehicle "
            "chargers are on level -1 and limited to four hours per car.",
        ),
        (
            "Meeting Rooms",
            "Rooms are booked in the calendar app. Release a booking you no longer "
            "need so colleagues can use the room.",
        ),
    ],
}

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


def write_search_corpus(directory: Path = SEARCH_CORPUS_DIR) -> None:
    """Write the known-answer search corpus (one PDF and three DOCX files)."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SEARCH_CORPUS_PDF_NAME).write_bytes(build_text_pdf(SEARCH_CORPUS_PDF_PAGES))
    for name, sections in SEARCH_CORPUS_DOCX.items():
        doc = Document()
        for heading, text in sections:
            doc.add_heading(heading, level=2)
            doc.add_paragraph(text)
        doc.save(str(directory / name))


def main() -> None:
    write_sample_pdf(FIXTURES_DIR / "sample.pdf")
    write_empty_pdf(FIXTURES_DIR / "empty.pdf")
    write_sample_docx(FIXTURES_DIR / "sample.docx")
    write_table_docx(FIXTURES_DIR / "table_sample.docx")
    write_search_corpus()
    print(f"Fixtures written to {FIXTURES_DIR}")


if __name__ == "__main__":
    main()

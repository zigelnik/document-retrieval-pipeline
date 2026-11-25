"""Tests for the ``manage_documents.py`` CLI (arguments, list output, delete flow).

The database connection and repository are replaced with an in-memory
catalog: no database and no network.
"""

from __future__ import annotations

import contextlib
import io
from uuid import uuid4

import pytest
from rich.console import Console

import manage_documents
from src.exceptions import DatabaseConnectionError
from tests.fakes import FakeCatalog, make_stored

# --- Argument parsing --------------------------------------------------------------


def test_parse_list() -> None:
    args = manage_documents.parse_args(["--list"])
    assert args.list is True
    assert args.delete is None
    assert args.yes is False


def test_parse_delete_with_yes() -> None:
    target = uuid4()
    args = manage_documents.parse_args(["--delete", str(target), "--yes"])
    assert args.delete == target
    assert args.yes is True


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "one of the arguments --list --delete is required"),
        (["--list", "--delete", str(uuid4())], "not allowed with argument"),
        (["--delete", "not-a-uuid"], "must be a document UUID"),
        (["--delete"], "expected one argument"),
        (["--list", "--yes"], "--yes can only be used with --delete"),
    ],
)
def test_invalid_arguments_exit_with_usage_error(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        manage_documents.parse_args(argv)
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


# --- Rendering ---------------------------------------------------------------------


def _render_list(documents, width: int = 200) -> str:
    output = io.StringIO()
    manage_documents.render_document_list(Console(file=output, width=width), documents)
    return output.getvalue()


def test_list_shows_every_required_field() -> None:
    doc = make_stored(
        filename="guide[1].pdf",
        source_path="/docs/guide[1].pdf",
        split_strategy="overlap",
        chunk_size=500,
        overlap=50,
        chunk_count=12,
    )
    text = _render_list([doc])
    for expected in (str(doc.id), "guide[1].pdf", "/docs/guide[1].pdf",
                     "overlap", "size 500", "overlap 50", "12", "Created", "Updated"):
        assert expected in text
    assert manage_documents.format_timestamp(doc.created_at) in text
    assert manage_documents.format_timestamp(doc.updated_at) in text
    assert "1 document, 12 chunks." in text


def _first_column_text(rendered: str) -> str:
    """Join the first table column's text across its wrapped lines."""
    lines = rendered.splitlines()
    header = next(i for i, line in enumerate(lines) if "Strategy" in line)
    width = lines[header].index("Strategy")
    return "".join(line[:width].strip() for line in lines[header + 2:])


def test_list_fits_80_columns_without_cropping() -> None:
    path = "C:/Users/someone/dev/a/very/long/folder/structure/with/many/levels/report.docx"
    doc = make_stored(source_path=path, split_strategy="overlap", overlap=200, chunk_count=1234)
    text = _render_list([doc], width=80)

    assert "…" not in text  # no column was truncated
    assert str(doc.id) in text  # the ID is never split
    assert path not in text  # the path wrapped at this width...
    assert path in _first_column_text(text)  # ...but every character is shown
    for expected in ("overlap 200", "1234", manage_documents.format_timestamp(doc.updated_at)):
        assert expected in text


def test_empty_list_prints_helpful_message() -> None:
    text = _render_list([])
    assert "No documents are indexed yet" in text
    assert "index_documents.py --file" in text


# --- main() with test doubles -------------------------------------------------------


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch):
    """Replace the connection and repository used by ``main``."""
    runtime = {"catalog": FakeCatalog(), "connect_kwargs": None}

    def fake_connect(**kwargs):
        runtime["connect_kwargs"] = kwargs
        return contextlib.nullcontext(object())

    monkeypatch.setattr(manage_documents, "connect", fake_connect)
    monkeypatch.setattr(
        manage_documents, "PostgresDocumentRepository", lambda conn: runtime["catalog"]
    )
    monkeypatch.setattr(manage_documents, "stdin_is_interactive", lambda: True)
    return runtime


def _answer_confirm(monkeypatch: pytest.MonkeyPatch, answer):
    asked: list[str] = []

    def fake_ask(prompt, **kwargs):
        asked.append(prompt)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(manage_documents.Confirm, "ask", fake_ask)
    return asked


def test_main_list(fake_runtime, capsys) -> None:
    docs = [make_stored(filename="b.pdf"), make_stored(filename="a.docx")]
    fake_runtime["catalog"] = FakeCatalog(docs)

    assert manage_documents.main(["--list"]) == 0

    out = capsys.readouterr().out
    assert fake_runtime["connect_kwargs"] == {"autocommit": True}
    assert out.index("a.docx") < out.index("b.pdf")
    assert "2 documents, 6 chunks." in out


def test_main_list_empty_exits_zero(fake_runtime, capsys) -> None:
    assert manage_documents.main(["--list"]) == 0
    assert "No documents are indexed yet" in capsys.readouterr().out


def test_main_delete_asks_and_deletes_on_yes(fake_runtime, monkeypatch, capsys) -> None:
    target = make_stored(filename="old.pdf", chunk_count=4)
    keep = make_stored()
    fake_runtime["catalog"] = catalog = FakeCatalog([target, keep])
    asked = _answer_confirm(monkeypatch, True)

    code = manage_documents.main(["--delete", str(target.id)])

    out = capsys.readouterr().out
    assert code == 0
    assert asked == ["Delete this document and its 4 chunks?"]
    assert "This document will be deleted:" in out
    assert str(target.id) in out and target.source_path in out
    assert f"Deleted document {target.id} ('old.pdf') and its 4 chunks." in out
    assert catalog.deleted == [target.id]
    assert catalog.documents == [keep]


@pytest.mark.parametrize("answer", [False, EOFError()])
def test_main_delete_declined_or_end_of_input_deletes_nothing(
    fake_runtime, monkeypatch, capsys, answer
) -> None:
    target = make_stored()
    fake_runtime["catalog"] = catalog = FakeCatalog([target])
    _answer_confirm(monkeypatch, answer)

    code = manage_documents.main(["--delete", str(target.id)])

    assert code == 1
    assert "Cancelled: nothing was deleted." in capsys.readouterr().out
    assert catalog.deleted == []


def test_main_delete_with_yes_skips_prompt(fake_runtime, monkeypatch, capsys) -> None:
    target = make_stored(chunk_count=1)
    fake_runtime["catalog"] = catalog = FakeCatalog([target])
    asked = _answer_confirm(monkeypatch, False)
    monkeypatch.setattr(manage_documents, "stdin_is_interactive", lambda: False)

    code = manage_documents.main(["--delete", str(target.id), "--yes"])

    assert code == 0
    assert asked == []
    assert "and its 1 chunk." in capsys.readouterr().out
    assert catalog.deleted == [target.id]


def test_main_delete_without_terminal_or_yes_refuses(fake_runtime, monkeypatch, capsys) -> None:
    target = make_stored()
    fake_runtime["catalog"] = catalog = FakeCatalog([target])
    asked = _answer_confirm(monkeypatch, True)
    monkeypatch.setattr(manage_documents, "stdin_is_interactive", lambda: False)

    code = manage_documents.main(["--delete", str(target.id)])

    err = capsys.readouterr().err
    assert code == 1
    assert "needs confirmation" in err
    assert "--yes" in err
    assert asked == []
    assert catalog.deleted == []


def test_main_delete_unknown_id_is_not_found(fake_runtime, monkeypatch, capsys) -> None:
    fake_runtime["catalog"] = catalog = FakeCatalog([make_stored()])
    asked = _answer_confirm(monkeypatch, True)
    missing = uuid4()

    code = manage_documents.main(["--delete", str(missing), "--yes"])

    err = capsys.readouterr().err
    assert code == 1
    assert f"No indexed document has the ID {missing}" in err
    assert "Traceback" not in err
    assert asked == []
    assert catalog.deleted == []


def test_main_reports_database_error_without_traceback(
    fake_runtime, monkeypatch, capsys
) -> None:
    def failing_connect(**kwargs):
        raise DatabaseConnectionError("Could not connect to PostgreSQL.")

    monkeypatch.setattr(manage_documents, "connect", failing_connect)

    assert manage_documents.main(["--list"]) == 1
    err = capsys.readouterr().err
    assert "Error: Could not connect to PostgreSQL." in err
    assert "Traceback" not in err

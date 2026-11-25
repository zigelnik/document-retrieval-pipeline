"""Tests for the ``search.py`` CLI (argument validation and output).

The embedder, database connection, and repository are replaced with test
doubles: no network and no database.
"""

from __future__ import annotations

import contextlib
from uuid import uuid4

import pytest

import search
from src.exceptions import (
    ConfigurationError,
    DatabaseConnectionError,
    EmbeddingError,
)
from src.models import SearchScope
from tests.fakes import FakeEmbedder, FakeSearchStore, make_search_result

# --- Argument parsing ------------------------------------------------------------


def test_parse_minimal_arguments_applies_defaults() -> None:
    args = search.parse_args(["--query", "login issue"])
    assert (args.query, args.top_k, args.filename) == ("login issue", 5, None)


def test_parse_all_arguments() -> None:
    args = search.parse_args(
        ["--query", "  VPN failure ", "--top-k", "100", "--filename", "guide.docx"]
    )
    assert (args.query, args.top_k, args.filename) == ("VPN failure", 100, "guide.docx")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "the following arguments are required: --query"),
        (["--query", ""], "query is empty"),
        (["--query", "   "], "query is empty"),
        (["--query", "x", "--top-k", "0"], "from 1 to 100"),
        (["--query", "x", "--top-k", "101"], "from 1 to 100"),
        (["--query", "x", "--top-k", "-3"], "from 1 to 100"),
        (["--query", "x", "--top-k", "five"], "must be an integer from 1 to 100"),
        (["--query", "x", "--top-k", "2.5"], "must be an integer from 1 to 100"),
        (["--query", "x", "--filename", " "], "filename filter is empty"),
    ],
)
def test_invalid_arguments_exit_with_usage_error(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        search.parse_args(argv)
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


def test_help_explains_scores_and_data_flow(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        search.parse_args(["--help"])
    out = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "1 - cosine distance" in out
    assert "sent to Google's Gemini API" in out


# --- main() with test doubles -------------------------------------------------------


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch):
    """Replace the embedder, connection, and repository used by ``main``."""
    runtime = {"store": FakeSearchStore(), "embedder": FakeEmbedder(), "connect_kwargs": None}

    def fake_connect(**kwargs):
        runtime["connect_kwargs"] = kwargs
        return contextlib.nullcontext(object())

    def fake_embedder(**kwargs):
        runtime["embedder_kwargs"] = kwargs
        return runtime["embedder"]

    monkeypatch.setattr(search, "GeminiEmbedder", fake_embedder)
    monkeypatch.setattr(search, "connect", fake_connect)
    monkeypatch.setattr(search, "PostgresDocumentRepository", lambda conn: runtime["store"])
    return runtime


def test_main_prints_ranked_results_with_metadata(fake_runtime, capsys) -> None:
    doc_a, doc_b = uuid4(), uuid4()
    fake_runtime["store"] = FakeSearchStore(
        [
            make_search_result(
                chunk_id=11, document_id=doc_a, filename="guide.pdf", chunk_index=2,
                page_number=3, split_strategy="overlap", cosine_similarity=0.81234,
                chunk_text="Restart the VPN client.",
            ),
            make_search_result(
                chunk_id=42, document_id=doc_b, filename="notes.docx", chunk_index=0,
                page_number=None, split_strategy="sentence", cosine_similarity=0.5,
                chunk_text="Check the network cable.",
            ),
        ],
        scope=SearchScope(chunk_count=17, document_count=4),
    )

    code = search.main(["--query", "vpn drops", "--top-k", "2"])

    out = capsys.readouterr().out
    assert code == 0
    assert fake_runtime["connect_kwargs"] == {"autocommit": True}
    assert '2 results for "vpn drops" (top-k 2; searched 17 chunks in 4 documents)' in out
    assert "#1  similarity 0.8123  guide.pdf, page 3" in out
    assert f"Document {doc_a}  |  chunk 2 (id 11)  |  strategy overlap" in out
    assert "Restart the VPN client." in out
    assert "#2  similarity 0.5000  notes.docx\n" in out  # DOCX: no page number
    assert f"Document {doc_b}  |  chunk 0 (id 42)  |  strategy sentence" in out
    assert out.index("#1") < out.index("#2")
    assert "not a guarantee of relevance" in out


def test_main_prints_chunk_text_literally(fake_runtime, capsys) -> None:
    fake_runtime["store"] = FakeSearchStore(
        [make_search_result(chunk_text="Use [bold]brackets[/bold] and [red] literally.")]
    )

    assert search.main(["--query", "brackets"]) == 0

    assert "Use [bold]brackets[/bold] and [red] literally." in capsys.readouterr().out


def test_main_wraps_long_chunk_text_instead_of_cropping(
    fake_runtime, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # Regression: with the console's soft wrapping, panel lines wider than the
    # terminal were cropped, silently hiding the end of the chunk.
    monkeypatch.setenv("COLUMNS", "60")
    words = [f"word{i:02d}" for i in range(40)]  # one ~280-character line
    fake_runtime["store"] = FakeSearchStore([make_search_result(chunk_text=" ".join(words))])

    assert search.main(["--query", "long"]) == 0

    out = capsys.readouterr().out
    missing = [word for word in words if word not in out]
    assert not missing, f"chunk text was cropped; missing {missing}"


def test_top_k_messages_are_consistent(capsys: pytest.CaptureFixture[str]) -> None:
    for value in ("101", "abc"):
        with pytest.raises(SystemExit):
            search.parse_args(["--query", "x", "--top-k", value])
        err = capsys.readouterr().err
        assert f"argument --top-k: must be an integer from 1 to 100 (got '{value}')" in err


def test_main_filename_filter_is_shown(fake_runtime, capsys) -> None:
    fake_runtime["store"] = FakeSearchStore([make_search_result(filename="guide.pdf")])

    assert search.main(["--query", "vpn", "--filename", "guide.pdf"]) == 0

    assert fake_runtime["store"].count_calls[0][1] == "guide.pdf"
    assert "1 result for \"vpn\" in 'guide.pdf'" in capsys.readouterr().out


def test_main_empty_database_prints_help_and_succeeds(fake_runtime, capsys) -> None:
    fake_runtime["store"] = FakeSearchStore(scope=SearchScope(0, 0))

    code = search.main(["--query", "anything"])

    captured = capsys.readouterr()
    assert code == 0
    assert "No documents are indexed yet" in captured.out
    assert "python index_documents.py" in captured.out
    assert "Traceback" not in captured.out + captured.err
    assert fake_runtime["embedder"].query_calls == []  # query not sent to Gemini


def test_main_unknown_filename_prints_help_and_succeeds(fake_runtime, capsys) -> None:
    fake_runtime["store"] = FakeSearchStore(scope=SearchScope(0, 0))

    code = search.main(["--query", "anything", "--filename", "missing.docx"])

    assert code == 0
    assert "No indexed chunks have the filename 'missing.docx'" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [
        ConfigurationError("GEMINI_API_KEY is not set."),
        DatabaseConnectionError("Could not connect to PostgreSQL."),
        EmbeddingError("Could not generate embeddings: Gemini API error (429)."),
    ],
)
def test_main_reports_errors_without_traceback(
    fake_runtime, monkeypatch: pytest.MonkeyPatch, capsys, error: Exception
) -> None:
    fake_runtime["store"] = FakeSearchStore([make_search_result()])
    fake_runtime["embedder"] = FakeEmbedder(error=error)
    if isinstance(error, ConfigurationError):
        def missing_key(**kwargs):
            raise error

        monkeypatch.setattr(search, "GeminiEmbedder", missing_key)

    code = search.main(["--query", "vpn"])

    err = capsys.readouterr().err
    assert code == 1
    assert f"Error: {error}" in err
    assert "Traceback" not in err


def test_main_reports_rate_limit_waits_on_stderr(fake_runtime, capsys) -> None:
    fake_runtime["store"] = FakeSearchStore([make_search_result()])

    assert search.main(["--query", "vpn"]) == 0
    notify = fake_runtime["embedder_kwargs"]["notify"]
    notify("Gemini per-minute rate limit reached; waiting 18 s before retrying (wait 1 of 5)")

    captured = capsys.readouterr()
    assert "waiting 18 s before retrying (wait 1 of 5)..." in captured.err
    assert "waiting 18 s" not in captured.out  # stdout stays reserved for results


def test_main_interrupt_exits_130(fake_runtime, capsys) -> None:
    fake_runtime["embedder"] = FakeEmbedder(error=KeyboardInterrupt())
    fake_runtime["store"] = FakeSearchStore([make_search_result()])

    assert search.main(["--query", "vpn"]) == 130
    assert "Interrupted." in capsys.readouterr().err

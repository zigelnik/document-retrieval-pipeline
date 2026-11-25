"""Tests for the ``index_documents.py`` CLI (argument validation and output).

The embedder, database connection, and repository are replaced with test
doubles: no network and no database.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from pathlib import Path
from uuid import uuid4

import pytest
from rich.console import Console

import index_documents
from src.duplicate_detector import DuplicateCandidate, MatchReason
from src.exceptions import ConfigurationError, EmbeddingError, EmbeddingQuotaExceededError
from src.indexing_service import ChunkSettings, DuplicateAction
from tests.fakes import FakeEmbedder, FakeStore, make_stored

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES / "sample.pdf"


# --- Argument parsing ------------------------------------------------------------


def test_parse_minimal_arguments_applies_defaults() -> None:
    args, settings = index_documents.parse_args(["--file", "a.pdf", "--strategy", "paragraph"])
    assert args.file == "a.pdf"
    assert args.on_duplicate == "ask"
    assert args.replace_id is None
    assert settings == ChunkSettings("paragraph", 1000, 0)


def test_parse_overlap_strategy_defaults_and_custom_values() -> None:
    _, default = index_documents.parse_args(["--file", "a.pdf", "--strategy", "overlap"])
    assert default == ChunkSettings("overlap", 1000, 200)
    _, custom = index_documents.parse_args(
        ["--file", "a.pdf", "--strategy", "overlap", "--chunk-size", "500", "--overlap", "50"]
    )
    assert custom == ChunkSettings("overlap", 500, 50)


def test_parse_replace_id() -> None:
    target = uuid4()
    args, _ = index_documents.parse_args(
        ["--file", "a.pdf", "--strategy", "sentence", "--on-duplicate", "replace",
         "--replace-id", str(target)]
    )
    assert args.replace_id == target


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--strategy", "paragraph"], "--file"),
        (["--file", "a.pdf"], "--strategy"),
        (["--file", "a.pdf", "--strategy", "semantic"], "invalid choice"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--chunk-size", "0"], "positive integer"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--chunk-size", "ten"], "must be an integer"),
        (["--file", "a.pdf", "--strategy", "overlap", "--overlap", "-1"], "non-negative"),
        (["--file", "a.pdf", "--strategy", "overlap", "--chunk-size", "100", "--overlap", "100"],
         "must be smaller than chunk_size"),
        (["--file", "a.pdf", "--strategy", "overlap", "--chunk-size", "150"],
         "must be smaller than chunk_size"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--overlap", "50"],
         "applies only to the 'overlap' strategy"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--on-duplicate", "keep"], "invalid choice"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--replace-id", str(uuid4())],
         "--replace-id can only be used with --on-duplicate replace"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--on-duplicate", "replace",
          "--replace-id", "not-a-uuid"], "must be a document UUID"),
    ],
)
def test_invalid_arguments_exit_with_usage_error(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        index_documents.parse_args(argv)
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


# --- main() with test doubles -------------------------------------------------------


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch):
    """Replace the embedder, connection, and repository used by ``main``."""
    runtime = {"store": FakeStore(), "embedder": FakeEmbedder(), "connect_kwargs": None}

    def fake_connect(**kwargs):
        runtime["connect_kwargs"] = kwargs
        return contextlib.nullcontext(object())

    def fake_embedder(**kwargs):
        runtime["embedder_kwargs"] = kwargs
        return runtime["embedder"]

    monkeypatch.setattr(index_documents, "GeminiEmbedder", fake_embedder)
    monkeypatch.setattr(index_documents, "connect", fake_connect)
    monkeypatch.setattr(index_documents, "PostgresDocumentRepository", lambda conn: runtime["store"])
    monkeypatch.setattr(index_documents, "stdin_is_interactive", lambda: False)
    return runtime


def test_main_indexes_file_and_prints_summary(fake_runtime, capsys) -> None:
    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 0
    assert fake_runtime["connect_kwargs"] == {"autocommit": True}
    [(document, chunks)] = fake_runtime["store"].inserted
    assert "indexed (new document)" in out
    assert "sample.pdf" in out
    assert str(document.id) in out
    assert "paragraph" in out
    assert "1000 characters" in out
    assert f"Chunks       {len(chunks)}" in out
    assert f"Embeddings   {len(chunks)}" in out
    assert "Elapsed" in out
    # Progress lines name stages only; document text is never printed.
    assert "Generating embeddings for" in out
    assert "Users who forget their password" not in out


def test_main_reports_rate_limit_waits_as_progress(fake_runtime, capsys) -> None:
    assert index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"]) == 0
    capsys.readouterr()

    fake_runtime["embedder_kwargs"]["notify"](
        "Gemini per-minute rate limit (100 requests per minute) reached; "
        "waiting 18 s before retrying (wait 1 of 5)"
    )

    assert "waiting 18 s before retrying (wait 1 of 5)..." in capsys.readouterr().out


def test_main_reports_quota_exhaustion_without_traceback(fake_runtime, capsys) -> None:
    fake_runtime["embedder"] = FakeEmbedder(
        error=EmbeddingQuotaExceededError(
            "Could not generate embeddings: Gemini API error (429 RESOURCE_EXHAUSTED): "
            "the daily quota (1,000 requests per day) is used up.",
            retry_after_seconds=70232.0,
        )
    )

    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])

    err = capsys.readouterr().err
    assert code == 1
    assert "daily quota (1,000 requests per day) is used up" in err
    assert "Traceback" not in err
    assert fake_runtime["store"].writes == 0


def test_main_reports_configuration_error_without_traceback(
    fake_runtime, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def missing_key(**kwargs):
        raise ConfigurationError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(index_documents, "GeminiEmbedder", missing_key)

    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])

    err = capsys.readouterr().err
    assert code == 1
    assert "Error: GEMINI_API_KEY is not set." in err
    assert "Traceback" not in err


def test_main_reports_missing_file(fake_runtime, tmp_path: Path, capsys) -> None:
    code = index_documents.main(["--file", str(tmp_path / "nope.pdf"), "--strategy", "sentence"])
    assert code == 1
    assert "File not found" in capsys.readouterr().err


def test_main_embedding_failure_exits_nonzero_and_writes_nothing(fake_runtime, capsys) -> None:
    fake_runtime["embedder"] = FakeEmbedder(error=EmbeddingError("Gemini API error (429)"))
    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])
    assert code == 1
    assert "Gemini API error (429)" in capsys.readouterr().err
    assert fake_runtime["store"].writes == 0


def _existing_sample() -> FakeStore:
    return FakeStore([make_stored(source_path=str(SAMPLE_PDF.resolve()), filename="sample.pdf")])


def test_main_ask_without_terminal_explains_explicit_policies(fake_runtime, capsys) -> None:
    fake_runtime["store"] = _existing_sample()
    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])
    assert code == 1
    assert "--on-duplicate skip, replace, or cancel" in capsys.readouterr().err
    assert fake_runtime["embedder"].calls == []


@pytest.mark.parametrize(
    ("policy", "expected_code", "expected_text"),
    [("skip", 0, "Skipped 'sample.pdf'"), ("cancel", 1, "Cancelled 'sample.pdf'")],
)
def test_main_skip_and_cancel(
    fake_runtime, capsys, policy: str, expected_code: int, expected_text: str
) -> None:
    fake_runtime["store"] = _existing_sample()
    code = index_documents.main(
        ["--file", str(SAMPLE_PDF), "--strategy", "paragraph", "--on-duplicate", policy]
    )
    out = capsys.readouterr().out
    assert code == expected_code
    assert expected_text in out
    assert "No changes were made" in out or "no changes were made" in out
    assert fake_runtime["store"].writes == 0


def test_main_replace(fake_runtime, capsys) -> None:
    fake_runtime["store"] = store = _existing_sample()
    code = index_documents.main(
        ["--file", str(SAMPLE_PDF), "--strategy", "sentence", "--on-duplicate", "replace"]
    )
    assert code == 0
    assert "replaced existing document" in capsys.readouterr().out
    assert store.replaced[0][0] == store.documents[0].id


def test_main_prompts_when_interactive(
    fake_runtime, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    fake_runtime["store"] = _existing_sample()
    monkeypatch.setattr(index_documents, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(index_documents.Prompt, "ask", lambda *a, **k: "skip")

    code = index_documents.main(["--file", str(SAMPLE_PDF), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 0
    assert "matches 1 indexed document:" in out
    assert "Skipped 'sample.pdf'" in out
    assert fake_runtime["store"].writes == 0


def test_null_device_stdin_is_not_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    # On Windows, NUL reports isatty() == True; it must still count as non-interactive.
    with open(os.devnull, encoding="utf-8") as null:
        monkeypatch.setattr(index_documents.sys, "stdin", null)
        assert index_documents.stdin_is_interactive() is False


def test_missing_stdin_is_not_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_documents.sys, "stdin", None)
    assert index_documents.stdin_is_interactive() is False


# --- Interactive duplicate prompt ------------------------------------------------------


def _resolver_with_answers(monkeypatch: pytest.MonkeyPatch, answers: list[str]):
    asked: list[str] = []

    def fake_ask(prompt, **kwargs):
        asked.append(prompt)
        return answers.pop(0)

    monkeypatch.setattr(index_documents.Prompt, "ask", fake_ask)
    output = io.StringIO()
    console = Console(file=output, width=200)
    return index_documents.prompt_resolver(console), asked, output


class _Prepared:
    filename = "sample[1].pdf"
    settings = ChunkSettings("paragraph", 1000, 0)


@pytest.mark.parametrize("answer", ["skip", "cancel"])
def test_prompt_returns_skip_or_cancel(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    resolve, _, output = _resolver_with_answers(monkeypatch, [answer])
    candidate = DuplicateCandidate(make_stored(), (MatchReason.SOURCE_PATH,))
    decision = resolve(_Prepared(), [candidate])
    assert decision.action is DuplicateAction(answer)
    text = output.getvalue()
    assert "sample[1].pdf" in text  # markup characters are escaped, not swallowed
    document = candidate.document
    for expected in (str(document.id), document.filename, document.source_path,
                     "paragraph, size 1000", "3 chunks", "Created:", "Updated:",
                     "same source path"):
        assert expected in text


def test_prompt_replace_same_source_needs_no_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve, asked, _ = _resolver_with_answers(monkeypatch, ["replace"])
    same = DuplicateCandidate(make_stored(), (MatchReason.SOURCE_PATH,))
    other = DuplicateCandidate(make_stored(), (MatchReason.CONTENT_HASH,))
    decision = resolve(_Prepared(), [same, other])
    assert decision.action is DuplicateAction.REPLACE
    assert decision.target_id is None
    assert len(asked) == 1


def test_prompt_replace_asks_which_of_several(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve, asked, _ = _resolver_with_answers(monkeypatch, ["replace", "2"])
    first = DuplicateCandidate(make_stored(), (MatchReason.FILE_HASH,))
    second = DuplicateCandidate(make_stored(), (MatchReason.CONTENT_HASH,))
    decision = resolve(_Prepared(), [first, second])
    assert decision.action is DuplicateAction.REPLACE
    assert decision.target_id == second.document.id
    assert len(asked) == 2


def test_prompt_end_of_input_cancels(monkeypatch: pytest.MonkeyPatch) -> None:
    def eof(*args, **kwargs):
        raise EOFError

    monkeypatch.setattr(index_documents.Prompt, "ask", eof)
    resolve = index_documents.prompt_resolver(Console(file=io.StringIO()))
    candidate = DuplicateCandidate(make_stored(), (MatchReason.FILE_HASH,))
    assert resolve(_Prepared(), [candidate]).action is DuplicateAction.CANCEL


# --- Folder mode: argument parsing ------------------------------------------------------


def test_parse_folder_arguments() -> None:
    args, settings = index_documents.parse_args(
        ["--folder", "docs", "--recursive", "--strategy", "overlap", "--chunk-size", "500"]
    )
    assert (args.folder, args.file, args.recursive, args.interactive) == ("docs", None, True, False)
    assert settings == ChunkSettings("overlap", 500, 200)


def test_parse_interactive_folder_without_strategy() -> None:
    args, settings = index_documents.parse_args(["--folder", "docs", "--interactive"])
    assert args.interactive is True
    assert settings is None


def test_parse_interactive_folder_validates_given_defaults() -> None:
    _, settings = index_documents.parse_args(
        ["--folder", "docs", "--interactive", "--strategy", "sentence", "--chunk-size", "700"]
    )
    assert settings == ChunkSettings("sentence", 700, 0)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "one of the arguments --file --folder is required"),
        (["--file", "a.pdf", "--folder", "d", "--strategy", "paragraph"], "not allowed with"),
        (["--file", "a.pdf", "--strategy", "paragraph", "--recursive"],
         "--recursive can only be used with --folder"),
        (["--file", "a.pdf", "--interactive"], "--interactive can only be used with --folder"),
        (["--folder", "d"], "the following arguments are required: --strategy"),
        (["--folder", "d", "--strategy", "paragraph", "--on-duplicate", "replace",
          "--replace-id", str(uuid4())], "--replace-id can only be used with --file"),
        (["--folder", "d", "--interactive", "--strategy", "paragraph", "--overlap", "50"],
         "applies only to the 'overlap' strategy"),
    ],
)
def test_invalid_folder_arguments_exit_with_usage_error(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        index_documents.parse_args(argv)
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


# --- Folder mode: selection parsing --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("all", [0, 1, 2, 3, 4]),
        (" ALL ", [0, 1, 2, 3, 4]),
        ("*", [0, 1, 2, 3, 4]),
        ("1,3", [0, 2]),
        ("3 1", [0, 2]),
        ("2-4", [1, 2, 3]),
        ("5, 1-2, 2", [0, 1, 4]),
        ("3-3", [2]),
    ],
)
def test_parse_selection(text: str, expected: list[int]) -> None:
    assert index_documents.parse_selection(text, 5) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one file number"),
        (" , ", "at least one file number"),
        ("0", "out of range; choose numbers from 1 to 5"),
        ("6", "out of range"),
        ("2-9", "out of range"),
        ("4-2", "backwards; write it as 2-4"),
        ("x", "'x' is not a file number"),
        ("1;2", "not a file number"),
        ("-1", "not a file number"),
    ],
)
def test_parse_selection_rejects_invalid_text(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        index_documents.parse_selection(text, 5)


# --- Folder mode: main() with test doubles ------------------------------------------------


@pytest.fixture
def folder(tmp_path: Path, make_docx) -> Path:
    """``tmp_path/docs`` with two documents and one ignored file (plus a nested docx)."""
    root = tmp_path / "docs"
    make_docx("docs/a.docx", ["Alpha content.", "More alpha."])
    root.joinpath("b.pdf").write_bytes(SAMPLE_PDF.read_bytes())
    root.joinpath("notes.txt").write_text("ignored", encoding="utf-8")
    make_docx("docs/sub/c.docx", ["Gamma content."])
    return root


def test_main_folder_indexes_each_file_and_prints_summary(fake_runtime, folder, capsys) -> None:
    code = index_documents.main(["--folder", str(folder), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Found 2 PDF/DOCX files" in out
    assert "(top level only); ignored 1 other file." in out
    assert "[1/2] a.docx" in out and "[2/2] b.pdf" in out
    assert "Batch summary" in out
    for label, value in (("Succeeded", "2 (2 indexed, 0 replaced)"), ("Skipped", "0"),
                         ("Failed", "0"), ("Ignored", "1 (not PDF/DOCX)")):
        assert re.search(rf"{label}\s+{re.escape(value)}", out)
    assert "Elapsed" in out
    assert [d.filename for d, _ in fake_runtime["store"].inserted] == ["a.docx", "b.pdf"]
    # Progress shows stages and file names only, never document text.
    assert "Alpha content" not in out


def test_main_folder_recursive_includes_subfolders(fake_runtime, folder, capsys) -> None:
    code = index_documents.main(
        ["--folder", str(folder), "--recursive", "--strategy", "sentence"]
    )
    assert code == 0
    assert "[3/3] sub/c.docx" in capsys.readouterr().out
    assert [d.filename for d, _ in fake_runtime["store"].inserted] == ["a.docx", "b.pdf", "c.docx"]


def test_main_folder_with_failed_file_continues_and_exits_1(
    fake_runtime, folder, capsys
) -> None:
    folder.joinpath("aa_broken.pdf").write_bytes(b"%PDF-1.4 broken")

    code = index_documents.main(["--folder", str(folder), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 1
    assert "failed: Could not read PDF 'aa_broken.pdf'" in out
    assert re.search(r"Failed\s+1", out)
    assert re.search(r"Succeeded\s+2", out)
    assert [d.filename for d, _ in fake_runtime["store"].inserted] == ["a.docx", "b.pdf"]


def test_main_folder_skip_policy_reports_skipped(fake_runtime, folder, capsys) -> None:
    existing = make_stored(source_path=str((folder / "a.docx").resolve()), filename="a.docx")
    fake_runtime["store"] = FakeStore([existing])

    code = index_documents.main(
        ["--folder", str(folder), "--strategy", "paragraph", "--on-duplicate", "skip"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert f"skipped: already indexed as {existing.id}" in out
    assert re.search(r"Skipped\s+1", out)


def test_main_folder_cancel_policy_stops_batch(fake_runtime, folder, capsys) -> None:
    existing = make_stored(source_path=str((folder / "a.docx").resolve()), filename="a.docx")
    fake_runtime["store"] = store = FakeStore([existing])

    code = index_documents.main(
        ["--folder", str(folder), "--strategy", "paragraph", "--on-duplicate", "cancel"]
    )

    out = capsys.readouterr().out
    assert code == 1
    assert "Batch cancelled: the remaining 1 file was not processed." in out
    assert "not processed" in out
    assert store.writes == 0


def test_main_folder_ask_with_terminal_prompts_per_duplicate(
    fake_runtime, folder, monkeypatch, capsys
) -> None:
    existing = make_stored(source_path=str((folder / "b.pdf").resolve()), filename="b.pdf")
    fake_runtime["store"] = FakeStore([existing])
    monkeypatch.setattr(index_documents, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(index_documents.Prompt, "ask", lambda *a, **k: "skip")

    code = index_documents.main(["--folder", str(folder), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 0
    assert "'b.pdf' matches 1 indexed document:" in out
    assert re.search(r"Skipped\s+1", out)


def test_main_folder_without_documents_exits_0_without_connecting(
    fake_runtime, tmp_path: Path, capsys
) -> None:
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

    code = index_documents.main(["--folder", str(tmp_path), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 0
    assert "No PDF or DOCX files found" in out
    assert "ignored 1 other file" in out
    assert "Use --recursive to include subfolders." in out
    assert fake_runtime["connect_kwargs"] is None
    assert "embedder_kwargs" not in fake_runtime


def test_main_missing_folder_exits_1(fake_runtime, tmp_path: Path, capsys) -> None:
    code = index_documents.main(["--folder", str(tmp_path / "nope"), "--strategy", "paragraph"])
    err = capsys.readouterr().err
    assert code == 1
    assert "Folder not found" in err
    assert "Traceback" not in err
    assert fake_runtime["connect_kwargs"] is None


def test_main_folder_configuration_error_exits_1(
    fake_runtime, folder, monkeypatch, capsys
) -> None:
    def missing_key(**kwargs):
        raise ConfigurationError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(index_documents, "GeminiEmbedder", missing_key)

    code = index_documents.main(["--folder", str(folder), "--strategy", "paragraph"])

    assert code == 1
    assert "Error: GEMINI_API_KEY is not set." in capsys.readouterr().err
    assert fake_runtime["store"].writes == 0


def test_main_folder_ctrl_c_prints_partial_summary_and_exits_130(
    fake_runtime, folder, capsys
) -> None:
    class InterruptOnPdf(FakeEmbedder):
        def embed_documents(self, texts):
            if any("password" in text.lower() for text in texts):  # sample.pdf text
                raise KeyboardInterrupt
            return super().embed_documents(texts)

    fake_runtime["embedder"] = InterruptOnPdf()

    code = index_documents.main(["--folder", str(folder), "--strategy", "paragraph"])

    out = capsys.readouterr().out
    assert code == 130
    assert "Interrupted during 'b.pdf': any unfinished database transaction was rolled back." in out
    assert re.search(r"Succeeded\s+1", out)
    assert [d.filename for d, _ in fake_runtime["store"].inserted] == ["a.docx"]


# --- Folder mode: interactive selection -----------------------------------------------------


def _scripted_prompts(monkeypatch: pytest.MonkeyPatch, answers: list) -> list[str]:
    """Answer Prompt/IntPrompt/Confirm questions in order; return the prompts asked."""
    asked: list[str] = []

    def ask(prompt, **kwargs):
        asked.append(str(prompt))
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    for prompt_class in (index_documents.Prompt, index_documents.IntPrompt,
                         index_documents.Confirm):
        monkeypatch.setattr(prompt_class, "ask", ask)
    return asked


@pytest.fixture
def interactive_runtime(fake_runtime, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(index_documents, "stdin_is_interactive", lambda: True)
    return fake_runtime


def test_interactive_selects_subset_and_shared_settings(
    interactive_runtime, folder, monkeypatch, capsys
) -> None:
    asked = _scripted_prompts(monkeypatch, ["2-3", "overlap", 500, 50, True])

    code = index_documents.main(["--folder", str(folder), "--recursive", "--interactive"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Discovered files" in out
    for name in ("a.docx", "b.pdf", "sub/c.docx"):
        assert name in out
    assert asked[0].startswith("Files to index")
    assert asked[1] == "Chunking strategy"
    assert asked[-1].startswith("Index 2 of 3 files with overlap, size 500, overlap 50?")
    assert "Gemini" in asked[-1]
    inserted = interactive_runtime["store"].inserted
    assert [d.filename for d, _ in inserted] == ["b.pdf", "c.docx"]
    assert {(d.split_strategy, d.chunk_size, d.overlap) for d, _ in inserted} == {
        ("overlap", 500, 50)
    }


def test_interactive_reprompts_invalid_selection_and_settings(
    interactive_runtime, folder, monkeypatch, capsys
) -> None:
    asked = _scripted_prompts(
        monkeypatch,
        ["7", "1", "overlap", 100, 100, "paragraph", 800, True],
    )

    code = index_documents.main(["--folder", str(folder), "--interactive"])

    out = capsys.readouterr().out
    assert code == 0
    assert "out of range; choose numbers from 1 to 2" in out
    assert "overlap (100) must be smaller than chunk_size (100)" in out
    assert asked.count("Chunking strategy") == 2
    [(document, _)] = interactive_runtime["store"].inserted
    assert (document.filename, document.split_strategy, document.chunk_size) == (
        "a.docx", "paragraph", 800,
    )


def test_interactive_uses_cli_values_as_prompt_defaults(
    interactive_runtime, folder, monkeypatch
) -> None:
    seen: dict[str, object] = {}

    def ask(prompt, **kwargs):
        seen[str(prompt).split(" (")[0]] = kwargs.get("default")
        return kwargs.get("default")

    for prompt_class in (index_documents.Prompt, index_documents.IntPrompt,
                         index_documents.Confirm):
        monkeypatch.setattr(prompt_class, "ask", ask)

    code = index_documents.main(
        ["--folder", str(folder), "--interactive", "--strategy", "overlap",
         "--chunk-size", "600", "--overlap", "60"]
    )

    assert code == 0
    assert seen["Files to index"] == "all"
    assert seen["Chunking strategy"] == "overlap"
    assert seen["Chunk size in characters"] == 600
    assert seen["Overlap in characters"] == 60
    assert {(d.chunk_size, d.overlap) for d, _ in interactive_runtime["store"].inserted} == {
        (600, 60)
    }


@pytest.mark.parametrize("final_answer", [False, EOFError()])
def test_interactive_declined_or_end_of_input_indexes_nothing(
    interactive_runtime, folder, monkeypatch, capsys, final_answer
) -> None:
    _scripted_prompts(monkeypatch, ["all", "paragraph", 1000, final_answer])

    code = index_documents.main(["--folder", str(folder), "--interactive"])

    assert code == 1
    assert "Cancelled: no files were indexed." in capsys.readouterr().out
    assert interactive_runtime["store"].writes == 0
    assert interactive_runtime["embedder"].calls == []


def test_interactive_requires_a_terminal(fake_runtime, folder, capsys) -> None:
    code = index_documents.main(["--folder", str(folder), "--interactive"])
    err = capsys.readouterr().err
    assert code == 1
    assert "--interactive needs an interactive terminal" in err
    assert fake_runtime["connect_kwargs"] is None

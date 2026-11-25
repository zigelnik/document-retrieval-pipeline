"""Tests for folder discovery and batch indexing (``src/folder_indexing.py``).

Batch tests run the real :class:`IndexingService` (the same one single-file
mode uses) with an in-memory store and a fake embedder: no network and no
database. Tests marked ``integration`` use the Docker Compose database.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from src.database import PostgresDocumentRepository
from src.duplicate_detector import DuplicateCandidate
from src.exceptions import (
    ChunkingValidationError,
    DatabaseOperationError,
    EmbeddingQuotaExceededError,
    SourceFileNotFoundError,
)
from src.folder_indexing import (
    BatchSummary,
    FileStatus,
    FolderIndexer,
    discover_documents,
)
from src.indexing_service import (
    ChunkSettings,
    DuplicateAction,
    DuplicateDecision,
    DuplicatePolicy,
    IndexingService,
    IndexingStatus,
    PreparedDocument,
)
from tests.fakes import FakeEmbedder, FakeStore, make_stored

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES / "sample.pdf"
SAMPLE_DOCX = FIXTURES / "sample.docx"
EMPTY_PDF = FIXTURES / "empty.pdf"
SETTINGS = ChunkSettings("paragraph", 1000, 0)


def _touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _names(scan_paths: Sequence[Path], root: Path) -> list[str]:
    return [p.relative_to(root.resolve()).as_posix() for p in scan_paths]


# --- Discovery ------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A folder with supported, unsupported, nested, and misleading entries."""
    root = tmp_path / "docs"
    for name in ("b.pdf", "A.DOCX", "c.Pdf", "notes.txt", "image.png", "noext",
                 "old.doc", "sub/d.docx", "sub/readme.md", "sub/deeper/e.pdf"):
        _touch(root / name)
    (root / "folder.pdf").mkdir()  # a directory with a document-like name
    _touch(root / "folder.pdf" / "inside.docx")
    (root / "empty_dir").mkdir()
    return root


def test_top_level_discovery_finds_only_pdf_and_docx_case_insensitively(tree: Path) -> None:
    scan = discover_documents(tree)

    assert scan.folder == tree.resolve()
    assert scan.recursive is False
    assert _names(scan.documents, tree) == ["A.DOCX", "b.pdf", "c.Pdf"]
    assert _names(scan.ignored, tree) == ["image.png", "noext", "notes.txt", "old.doc"]
    assert scan.unreadable_folders == ()


def test_recursive_discovery_includes_subfolders_in_stable_order(tree: Path) -> None:
    scan = discover_documents(tree, recursive=True)

    assert _names(scan.documents, tree) == [
        "A.DOCX", "b.pdf", "c.Pdf", "folder.pdf/inside.docx", "sub/d.docx", "sub/deeper/e.pdf",
    ]
    assert _names(scan.ignored, tree) == [
        "image.png", "noext", "notes.txt", "old.doc", "sub/readme.md",
    ]


def test_directory_named_like_a_document_is_not_a_document(tree: Path) -> None:
    scan = discover_documents(tree)
    assert tree.resolve() / "folder.pdf" not in scan.documents
    assert tree.resolve() / "folder.pdf" not in scan.ignored


def test_relative_paths_use_forward_slashes(tree: Path) -> None:
    scan = discover_documents(tree, recursive=True)
    assert scan.relative(tree.resolve() / "sub" / "deeper" / "e.pdf") == "sub/deeper/e.pdf"


def test_empty_folder_has_no_documents(tmp_path: Path) -> None:
    scan = discover_documents(tmp_path)
    assert scan.documents == ()
    assert scan.ignored == ()


def test_missing_folder_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceFileNotFoundError, match="Folder not found"):
        discover_documents(tmp_path / "missing")


def test_file_instead_of_folder_is_rejected_with_hint(tmp_path: Path) -> None:
    path = _touch(tmp_path / "a.pdf")
    with pytest.raises(SourceFileNotFoundError, match="Not a folder.*--file"):
        discover_documents(path)


def test_relative_folder_is_resolved(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tree.parent)
    scan = discover_documents("docs")
    assert scan.folder == tree.resolve()
    assert all(path.is_absolute() for path in scan.documents)


# --- Batch processing --------------------------------------------------------------


class _Clock:
    """A fake clock advancing one second per reading."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


class _SelectiveEmbedder(FakeEmbedder):
    """Fails (with ``error``) only for the call whose texts contain ``marker``."""

    def __init__(self, marker: str, error: BaseException) -> None:
        super().__init__()
        self._marker = marker
        self._selective_error = error

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if any(self._marker in text for text in texts):
            self.calls.append(list(texts))
            raise self._selective_error
        return super().embed_documents(texts)


class _SelectiveStore(FakeStore):
    """Fails inserts for one filename, like a rolled-back transaction."""

    def __init__(self, failing_filename: str) -> None:
        super().__init__()
        self._failing = failing_filename

    def insert_document(self, document, chunks) -> None:
        if document.filename == self._failing:
            raise DatabaseOperationError(
                f"Could not save '{document.filename}': database error (CheckViolation). "
                "The transaction was rolled back; no changes were made."
            )
        super().insert_document(document, chunks)


def _indexer(store: FakeStore | None = None, embedder: FakeEmbedder | None = None):
    store = store if store is not None else FakeStore()
    embedder = embedder if embedder is not None else FakeEmbedder()
    service = IndexingService(store, embedder, clock=_Clock())
    return FolderIndexer(service, clock=_Clock()), store, embedder


def _folder(tmp_path: Path, make_docx, names: Sequence[str]) -> list[Path]:
    """Create files in order: ``*.docx`` with unique text, plus special names."""
    paths = []
    for name in names:
        target = tmp_path / "batch" / name
        if name.startswith("corrupt"):
            paths.append(_touch(target, b"%PDF-1.4 this is not really a PDF"))
        elif name.startswith("empty"):
            target.parent.mkdir(parents=True, exist_ok=True)
            paths.append(Path(shutil.copy(EMPTY_PDF, target)))
        elif name.endswith(".pdf"):
            target.parent.mkdir(parents=True, exist_ok=True)
            paths.append(Path(shutil.copy(SAMPLE_PDF, target)))
        else:
            paths.append(make_docx(f"batch/{name}", [f"Unique content of {name}.", "Second."]))
    return paths


def test_every_file_is_indexed_independently(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.pdf", "c.docx"])
    indexer, store, embedder = _indexer()

    summary = indexer.run(files, SETTINGS, ignored_count=2)

    assert [o.status for o in summary.outcomes] == [FileStatus.SUCCEEDED] * 3
    assert (summary.succeeded, summary.skipped, summary.failed) == (3, 0, 0)
    assert summary.ignored_count == 2
    assert summary.not_processed == ()
    assert not summary.cancelled and not summary.interrupted
    # One insert (= one transaction) per file, in order, with the shared settings.
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx", "b.pdf", "c.docx"]
    assert {(d.split_strategy, d.chunk_size, d.overlap) for d, _ in store.inserted} == {
        ("paragraph", 1000, 0)
    }
    assert len(embedder.calls) == 3
    assert all(o.result.status is IndexingStatus.INDEXED for o in summary.outcomes)


def test_processing_continues_after_individual_failures(tmp_path: Path, make_docx) -> None:
    files = _folder(
        tmp_path, make_docx, ["a.docx", "corrupt.pdf", "empty.pdf", "d.docx"]
    )
    indexer, store, embedder = _indexer()

    summary = indexer.run(files, SETTINGS)

    assert [o.status for o in summary.outcomes] == [
        FileStatus.SUCCEEDED, FileStatus.FAILED, FileStatus.FAILED, FileStatus.SUCCEEDED,
    ]
    assert (summary.succeeded, summary.failed) == (2, 2)
    assert "corrupt or unreadable" in summary.outcomes[1].error
    assert "no extractable text" in summary.outcomes[2].error
    assert summary.outcomes[1].result is None
    # Only the two good files were embedded and stored; the last one after the failures.
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx", "d.docx"]
    assert len(embedder.calls) == 2


def test_embedding_failure_fails_only_that_file(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx", "c.docx"])
    error = EmbeddingQuotaExceededError("the daily quota (1,000 requests per day) is used up.")
    indexer, store, _ = _indexer(embedder=_SelectiveEmbedder("of b.docx", error))

    summary = indexer.run(files, SETTINGS)

    assert [o.status for o in summary.outcomes] == [
        FileStatus.SUCCEEDED, FileStatus.FAILED, FileStatus.SUCCEEDED,
    ]
    assert "daily quota" in summary.outcomes[1].error
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx", "c.docx"]


def test_database_failure_fails_only_that_file(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx", "c.docx"])
    indexer, store, _ = _indexer(store=_SelectiveStore("b.docx"))

    summary = indexer.run(files, SETTINGS)

    assert [o.status for o in summary.outcomes] == [
        FileStatus.SUCCEEDED, FileStatus.FAILED, FileStatus.SUCCEEDED,
    ]
    assert "rolled back" in summary.outcomes[1].error
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx", "c.docx"]


def test_skip_policy_skips_duplicates_without_embedding(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx"])
    existing = make_stored(source_path=str(files[0].resolve()), filename="a.docx")
    indexer, store, embedder = _indexer(store=FakeStore([existing]))

    summary = indexer.run(files, SETTINGS, on_duplicate=DuplicatePolicy.SKIP)

    assert [o.status for o in summary.outcomes] == [FileStatus.SKIPPED, FileStatus.SUCCEEDED]
    assert summary.outcomes[0].result.candidates[0].document.id == existing.id
    assert [doc.filename for doc, _ in store.inserted] == ["b.docx"]
    assert len(embedder.calls) == 1  # the skipped file was never sent to Gemini


def test_replace_policy_replaces_the_same_source(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx"])
    existing = make_stored(source_path=str(files[0].resolve()), filename="a.docx")
    indexer, store, _ = _indexer(store=FakeStore([existing]))

    summary = indexer.run(files, SETTINGS, on_duplicate="replace")

    assert summary.succeeded == 2
    assert summary.outcomes[0].result.status is IndexingStatus.REPLACED
    assert [doc_id for doc_id, _, _ in store.replaced] == [existing.id]
    assert [doc.filename for doc, _ in store.inserted] == ["b.docx"]


def test_cancel_stops_the_batch_and_changes_nothing_more(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx", "c.docx", "d.docx"])
    existing = make_stored(source_path=str(files[1].resolve()), filename="b.docx")
    indexer, store, _ = _indexer(store=FakeStore([existing]))

    summary = indexer.run(files, SETTINGS, on_duplicate=DuplicatePolicy.CANCEL)

    assert [o.status for o in summary.outcomes] == [FileStatus.SUCCEEDED, FileStatus.CANCELLED]
    assert summary.cancelled
    assert summary.not_processed == tuple(files[2:])
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx"]  # earlier file kept


def test_ask_without_terminal_fails_only_the_duplicate(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx"])
    existing = make_stored(source_path=str(files[0].resolve()), filename="a.docx")
    indexer, store, _ = _indexer(store=FakeStore([existing]))

    summary = indexer.run(files, SETTINGS, on_duplicate=DuplicatePolicy.ASK, resolver=None)

    assert [o.status for o in summary.outcomes] == [FileStatus.FAILED, FileStatus.SUCCEEDED]
    assert "--on-duplicate skip, replace, or cancel" in summary.outcomes[0].error
    assert [doc.filename for doc, _ in store.inserted] == ["b.docx"]


def test_ask_uses_the_resolver_for_each_duplicate(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx", "c.docx"])
    stored = [
        make_stored(source_path=str(files[0].resolve()), filename="a.docx"),
        make_stored(source_path=str(files[2].resolve()), filename="c.docx"),
    ]
    asked: list[str] = []
    answers = [DuplicateAction.SKIP, DuplicateAction.REPLACE]

    def resolver(prepared: PreparedDocument, candidates: Sequence[DuplicateCandidate]):
        asked.append(prepared.filename)
        return DuplicateDecision(answers.pop(0))

    indexer, store, _ = _indexer(store=FakeStore(stored))
    summary = indexer.run(files, SETTINGS, resolver=resolver)

    assert asked == ["a.docx", "c.docx"]
    assert [o.status for o in summary.outcomes] == [
        FileStatus.SKIPPED, FileStatus.SUCCEEDED, FileStatus.SUCCEEDED,
    ]
    assert [doc_id for doc_id, _, _ in store.replaced] == [stored[1].id]


def test_ctrl_c_stops_the_batch_and_reports_finished_files(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx", "c.docx"])
    indexer, store, _ = _indexer(embedder=_SelectiveEmbedder("of b.docx", KeyboardInterrupt()))

    summary = indexer.run(files, SETTINGS)

    assert summary.interrupted
    assert summary.interrupted_path == files[1]
    assert [o.path for o in summary.outcomes] == [files[0]]
    assert summary.not_processed == (files[2],)
    assert [doc.filename for doc, _ in store.inserted] == ["a.docx"]


def test_invalid_settings_are_rejected_before_any_file(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx"])
    indexer, store, _ = _indexer()

    with pytest.raises(ChunkingValidationError):
        indexer.run(files, ChunkSettings("overlap", 100, 100))

    assert store.lookups == []


def test_callbacks_report_position_and_each_outcome(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "corrupt.pdf"])
    indexer, _, _ = _indexer()
    started: list[tuple[int, int, Path]] = []
    done: list[FileStatus] = []
    stages: list[str] = []

    indexer.run(
        files,
        SETTINGS,
        progress=stages.append,
        on_file_start=lambda i, n, p: started.append((i, n, p)),
        on_file_done=lambda outcome: done.append(outcome.status),
    )

    assert started == [(1, 2, files[0]), (2, 2, files[1])]
    assert done == [FileStatus.SUCCEEDED, FileStatus.FAILED]
    assert stages[0] == "Extracting text from a.docx"
    assert "Saving to database" in stages


def test_elapsed_times_come_from_the_clock(tmp_path: Path, make_docx) -> None:
    files = _folder(tmp_path, make_docx, ["a.docx", "b.docx"])
    indexer, _, _ = _indexer()

    summary = indexer.run(files, SETTINGS)

    # The fake clock advances 1 s per reading: start, then start/end per file, then end.
    assert [o.elapsed_seconds for o in summary.outcomes] == [1.0, 1.0]
    assert summary.elapsed_seconds == 5.0


def test_empty_file_list_gives_empty_summary() -> None:
    indexer, store, _ = _indexer()
    summary = indexer.run([], SETTINGS, ignored_count=3)
    assert summary == BatchSummary((), (), 3, summary.elapsed_seconds)
    assert store.writes == 0


# --- Integration ---------------------------------------------------------------------


@pytest.mark.integration
def test_integration_folder_batch_stores_each_file_in_its_own_transaction(
    db_conn, tmp_path: Path, make_docx
) -> None:
    make_docx("batch/a.docx", ["Alpha policy text.", "More alpha."])
    make_docx("batch/sub/b.docx", ["Beta policy text."])
    # Same extracted text as a.docx at another path: a content duplicate.
    make_docx("batch/sub/copy_of_a.docx", ["Alpha policy text.", "More alpha."])
    _touch(tmp_path / "batch" / "broken.pdf", b"%PDF-1.4 not a pdf")
    _touch(tmp_path / "batch" / "notes.txt", b"ignored")

    scan = discover_documents(tmp_path / "batch", recursive=True)
    assert len(scan.documents) == 4 and len(scan.ignored) == 1

    service = IndexingService(PostgresDocumentRepository(db_conn), FakeEmbedder())
    summary = FolderIndexer(service).run(
        scan.documents, SETTINGS, on_duplicate=DuplicatePolicy.SKIP,
        ignored_count=len(scan.ignored),
    )

    by_name = {scan.relative(o.path): o.status for o in summary.outcomes}
    assert by_name == {
        "a.docx": FileStatus.SUCCEEDED,
        "broken.pdf": FileStatus.FAILED,
        "sub/b.docx": FileStatus.SUCCEEDED,
        "sub/copy_of_a.docx": FileStatus.SKIPPED,  # matched the document stored earlier
    }
    rows = db_conn.execute(
        "SELECT d.filename, COUNT(c.id) FROM documents AS d "
        "JOIN document_chunks AS c ON c.document_id = d.id "
        "WHERE starts_with(d.source_path, %s) GROUP BY d.filename ORDER BY d.filename",
        (str(tmp_path.resolve()),),
    ).fetchall()
    assert [name for name, _ in rows] == ["a.docx", "b.docx"]
    assert all(count >= 1 for _, count in rows)

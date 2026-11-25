"""Folder indexing: discover PDF/DOCX files and index each one independently.

Every file goes through :meth:`IndexingService.index_file`, the same pipeline
and duplicate handling as single-file indexing, with one shared set of chunk
settings. Each file is indexed in its own database transaction, so a failure
leaves earlier files stored and does not stop the remaining files
(docs/PROJECT_SPEC.md section 9).

A duplicate decision of ``cancel`` (from ``--on-duplicate cancel`` or the
interactive prompt) stops the batch: the files after it are not processed.
``skip`` skips only the current file.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.chunking import validate_chunk_settings
from src.exceptions import DocumentPipelineError, SourceFileNotFoundError
from src.extractors import SUPPORTED_EXTENSIONS
from src.indexing_service import (
    ChunkSettings,
    DuplicatePolicy,
    DuplicateResolver,
    IndexingResult,
    IndexingService,
    IndexingStatus,
    ProgressCallback,
)


@dataclass(frozen=True)
class FolderScan:
    """The result of scanning a folder for indexable documents.

    ``documents`` are the PDF/DOCX files in a stable order (case-insensitive
    by path relative to ``folder``). ``ignored`` are other regular files.
    ``unreadable_folders`` are subfolders that could not be listed.
    """

    folder: Path
    recursive: bool
    documents: tuple[Path, ...]
    ignored: tuple[Path, ...]
    unreadable_folders: tuple[Path, ...] = ()

    def relative(self, path: Path) -> str:
        """``path`` relative to the scanned folder, with ``/`` separators."""
        try:
            return path.relative_to(self.folder).as_posix()
        except ValueError:
            return str(path)


def discover_documents(folder: str | Path, *, recursive: bool = False) -> FolderScan:
    """Find the .pdf and .docx files in ``folder`` (case-insensitive extensions).

    Args:
        folder: The folder to scan.
        recursive: Also scan subfolders. Symbolic links to folders are not
            followed, so a link cycle cannot cause an endless scan.

    Raises:
        SourceFileNotFoundError: If ``folder`` does not exist, is not a
            folder, or cannot be listed.
    """
    root = Path(folder)
    if not root.exists():
        raise SourceFileNotFoundError(f"Folder not found: {root}")
    if not root.is_dir():
        raise SourceFileNotFoundError(
            f"Not a folder: {root}. Use --file to index a single file."
        )
    root = root.resolve()

    documents: list[Path] = []
    ignored: list[Path] = []
    unreadable: list[Path] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                listed = list(entries)
        except OSError as exc:
            if directory == root:
                raise SourceFileNotFoundError(
                    f"Could not list folder {root} ({type(exc).__name__})."
                ) from None
            unreadable.append(directory)
            continue
        for entry in listed:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if recursive:
                    pending.append(path)
            elif entry.is_file():
                if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    documents.append(path)
                else:
                    ignored.append(path)

    def order(path: Path) -> tuple[str, str]:
        relative = path.relative_to(root).as_posix()
        return (relative.lower(), relative)

    return FolderScan(
        folder=root,
        recursive=recursive,
        documents=tuple(sorted(documents, key=order)),
        ignored=tuple(sorted(ignored, key=order)),
        unreadable_folders=tuple(sorted(unreadable, key=order)),
    )


class FileStatus(str, Enum):
    """Outcome of one file in a batch."""

    SUCCEEDED = "succeeded"  # Indexed as a new document, or replaced one.
    SKIPPED = "skipped"
    FAILED = "failed"
    CANCELLED = "cancelled"  # The duplicate decision was cancel; the batch stopped.


@dataclass(frozen=True)
class FileOutcome:
    """What happened to one file. ``result`` is ``None`` when the file failed."""

    path: Path
    status: FileStatus
    elapsed_seconds: float
    result: IndexingResult | None = None
    error: str | None = None


@dataclass(frozen=True)
class BatchSummary:
    """Totals and per-file outcomes of a folder indexing run.

    ``not_processed`` lists files never started because the batch was
    cancelled or interrupted. ``interrupted_path`` is the file in progress
    when Ctrl+C was pressed (its unfinished transaction was rolled back).
    """

    outcomes: tuple[FileOutcome, ...]
    not_processed: tuple[Path, ...]
    ignored_count: int
    elapsed_seconds: float
    interrupted_path: Path | None = None

    def count(self, status: FileStatus) -> int:
        """Number of files with ``status``."""
        return sum(1 for outcome in self.outcomes if outcome.status is status)

    @property
    def succeeded(self) -> int:
        return self.count(FileStatus.SUCCEEDED)

    @property
    def skipped(self) -> int:
        return self.count(FileStatus.SKIPPED)

    @property
    def failed(self) -> int:
        return self.count(FileStatus.FAILED)

    @property
    def cancelled(self) -> bool:
        """True when a duplicate decision of ``cancel`` stopped the batch."""
        return self.count(FileStatus.CANCELLED) > 0

    @property
    def interrupted(self) -> bool:
        """True when the batch was stopped with Ctrl+C."""
        return self.interrupted_path is not None


FileStartCallback = Callable[[int, int, Path], None]
"""Called before each file with its 1-based position, the total, and its path."""

FileDoneCallback = Callable[[FileOutcome], None]


class FolderIndexer:
    """Index a list of files one at a time with :class:`IndexingService`."""

    def __init__(
        self, service: IndexingService, *, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._service = service
        self._clock = clock

    def run(
        self,
        files: Sequence[Path],
        settings: ChunkSettings,
        *,
        on_duplicate: DuplicatePolicy = DuplicatePolicy.ASK,
        resolver: DuplicateResolver | None = None,
        progress: ProgressCallback | None = None,
        on_file_start: FileStartCallback | None = None,
        on_file_done: FileDoneCallback | None = None,
        ignored_count: int = 0,
    ) -> BatchSummary:
        """Index each file independently with the same settings and duplicate policy.

        An expected error (any :class:`DocumentPipelineError`) fails only the
        file it occurred in; processing continues with the next file. A
        ``cancel`` decision stops the batch. Ctrl+C stops the batch and still
        returns the summary of the files finished so far.

        Args:
            files: The files to index, in order.
            settings: Chunk settings shared by every file.
            on_duplicate: Duplicate policy applied to every file.
            resolver: Interactive duplicate prompt; ``None`` without a terminal,
                in which case a duplicate under ``ask`` fails that file.
            progress: Stage descriptions from the indexing service.
            on_file_start: Called before each file.
            on_file_done: Called with each file's outcome.
            ignored_count: Unsupported files skipped during discovery, for the summary.

        Raises:
            ChunkingValidationError: If ``settings`` are invalid (before any file).
        """
        validate_chunk_settings(settings.strategy, settings.chunk_size, settings.overlap)
        policy = DuplicatePolicy(on_duplicate)
        started = self._clock()
        outcomes: list[FileOutcome] = []
        interrupted_path: Path | None = None
        total = len(files)
        position = 0

        while position < total:
            path = files[position]
            if on_file_start is not None:
                on_file_start(position + 1, total, path)
            file_started = self._clock()
            try:
                outcome = self._index_one(path, settings, policy, resolver, progress, file_started)
            except KeyboardInterrupt:
                interrupted_path = path
                break
            outcomes.append(outcome)
            position += 1
            if on_file_done is not None:
                on_file_done(outcome)
            if outcome.status is FileStatus.CANCELLED:
                break

        return BatchSummary(
            outcomes=tuple(outcomes),
            not_processed=tuple(files[position + (interrupted_path is not None):]),
            ignored_count=ignored_count,
            elapsed_seconds=self._clock() - started,
            interrupted_path=interrupted_path,
        )

    def _index_one(
        self,
        path: Path,
        settings: ChunkSettings,
        policy: DuplicatePolicy,
        resolver: DuplicateResolver | None,
        progress: ProgressCallback | None,
        started: float,
    ) -> FileOutcome:
        try:
            result = self._service.index_file(
                path, settings, on_duplicate=policy, resolver=resolver, progress=progress
            )
        except DocumentPipelineError as exc:
            return FileOutcome(
                path, FileStatus.FAILED, self._clock() - started, error=str(exc)
            )
        return FileOutcome(path, _file_status(result), self._clock() - started, result=result)


def _file_status(result: IndexingResult) -> FileStatus:
    if result.status in (IndexingStatus.INDEXED, IndexingStatus.REPLACED):
        return FileStatus.SUCCEEDED
    if result.status is IndexingStatus.SKIPPED:
        return FileStatus.SKIPPED
    return FileStatus.CANCELLED

"""Folder indexing: discover PDF/DOCX files in a folder.

Discovery is local and read-only: it lists the files that folder indexing
will process and counts the unsupported files it ignores.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.exceptions import SourceFileNotFoundError
from src.extractors import SUPPORTED_EXTENSIONS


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

"""Tests for folder discovery (``src/folder_indexing.py``).

No network and no database.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from src.exceptions import SourceFileNotFoundError
from src.folder_indexing import discover_documents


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

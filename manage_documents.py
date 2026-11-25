"""List indexed documents, or delete one document and all of its chunks.

Examples:
    python manage_documents.py --list
    python manage_documents.py --delete <DOCUMENT_UUID>
    python manage_documents.py --delete <DOCUMENT_UUID> --yes

Deletion asks for confirmation unless ``--yes`` is given. A document's chunks
are deleted with it by the database's foreign key cascade. Nothing is sent to
Gemini by this script.

This script only parses arguments, asks for confirmation, and renders output;
the logic lives in ``src.document_manager`` and the SQL in ``src.database``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm
from rich.table import Table

from src.database import PostgresDocumentRepository, connect
from src.document_manager import DocumentManager
from src.exceptions import DocumentPipelineError
from src.models import StoredDocument
from src.terminal import (
    document_id_argument,
    format_settings,
    format_timestamp,
    plural,
    stdin_is_interactive,
)

EXIT_OK = 0  # Listed (even when empty), or deleted.
EXIT_FAILED = 1  # Errors, unknown ID, or deletion declined / not confirmed.
EXIT_INTERRUPTED = 130

_EPILOG = """\
--delete shows the document and the number of chunks that will be deleted,
then asks for confirmation. --yes skips the prompt for scripted use. Without
--yes and without an interactive terminal, nothing is deleted (exit code 1).

Deleting a document also deletes all of its chunks (foreign key cascade).
Individual chunk deletion and delete-all are not supported.
"""


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the document management CLI."""
    parser = argparse.ArgumentParser(
        prog="manage_documents.py",
        description="List indexed documents, or delete one document and its chunks.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list all indexed documents")
    action.add_argument(
        "--delete",
        type=document_id_argument,
        metavar="UUID",
        help="delete the document with this ID and all of its chunks",
    )
    parser.add_argument(
        "--yes", action="store_true", help="with --delete: delete without asking for confirmation"
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate arguments. Exits with status 2 on invalid input."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.yes and args.delete is None:
        parser.error("--yes can only be used with --delete")
    return args


# --- Rendering ---------------------------------------------------------------


def render_document_list(console: Console, documents: Sequence[StoredDocument]) -> None:
    """Print all documents as a table, or a helpful message when there are none.

    Each row stacks filename, source path, and ID in one cell, and the settings
    and timestamps one per line, so the table fits an 80-column terminal
    without cropping: long paths wrap, and the 36-character ID is never split.
    """
    if not documents:
        console.print(
            "No documents are indexed yet. Index one with, for example: "
            "python index_documents.py --file PATH --strategy paragraph"
        )
        return
    table = Table(box=box.SIMPLE_HEAD, show_lines=True, pad_edge=False)
    table.add_column("Document (filename, path, ID)", overflow="fold", min_width=36, ratio=1)
    table.add_column("Strategy", overflow="fold")
    table.add_column("Chunks", justify="right", no_wrap=True)
    table.add_column("Created / Updated", no_wrap=True, min_width=16)
    for doc in documents:
        settings = format_settings(doc.split_strategy, doc.chunk_size, doc.overlap)
        table.add_row(
            f"[bold]{escape(doc.filename)}[/bold]\n[dim]{escape(doc.source_path)}[/dim]\n{doc.id}",
            settings.replace(", ", "\n"),
            str(doc.chunk_count),
            f"{format_timestamp(doc.created_at)}\n{format_timestamp(doc.updated_at)}",
        )
    console.print(table)
    total_chunks = sum(doc.chunk_count for doc in documents)
    console.print(
        f"{len(documents)} {plural(len(documents), 'document')}, "
        f"{total_chunks} {plural(total_chunks, 'chunk')}."
    )


def describe_document(document: StoredDocument) -> str:
    """Rich markup with one labelled line per field (IDs and paths are never split)."""
    return (
        f"  Document:  {document.id}\n"
        f"  File:      {escape(document.filename)}\n"
        f"  Path:      {escape(document.source_path)}\n"
        f"  Strategy:  "
        f"{format_settings(document.split_strategy, document.chunk_size, document.overlap)}\n"
        f"  Chunks:    {document.chunk_count}\n"
        f"  Created:   {format_timestamp(document.created_at)}   "
        f"Updated: {format_timestamp(document.updated_at)}"
    )


def confirm_deletion(console: Console, document: StoredDocument) -> bool:
    """Show the document and ask whether to delete it. End of input means no."""
    count = document.chunk_count
    console.print("This document will be deleted:")
    console.print(describe_document(document))
    try:
        return Confirm.ask(
            f"Delete this document and its {count} {plural(count, 'chunk')}?",
            default=False,
            console=console,
        )
    except EOFError:
        return False


# --- Commands ----------------------------------------------------------------


def run_list(manager: DocumentManager, console: Console) -> int:
    """``--list``: print every indexed document."""
    render_document_list(console, manager.list_documents())
    return EXIT_OK


def run_delete(
    manager: DocumentManager,
    args: argparse.Namespace,
    console: Console,
    errors: Console,
) -> int:
    """``--delete``: confirm (unless ``--yes``), then delete the document."""
    document = manager.get_document(args.delete)
    if not args.yes:
        if not stdin_is_interactive():
            errors.print(
                f"[red]Error:[/red] Deleting document {document.id} needs confirmation, but "
                "there is no interactive terminal to ask in. Nothing was deleted. Re-run "
                "with --yes to delete without a prompt."
            )
            return EXIT_FAILED
        if not confirm_deletion(console, document):
            console.print("Cancelled: nothing was deleted.")
            return EXIT_FAILED
    deleted = manager.delete_document(document.id)
    count = deleted.chunk_count
    console.print(
        f"[green]Deleted[/green] document {deleted.id} ('{escape(deleted.filename)}') "
        f"and its {count} {plural(count, 'chunk')}."
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = parse_args(argv)
    console = Console(highlight=False, soft_wrap=True)
    errors = Console(stderr=True, highlight=False, soft_wrap=True)

    try:
        with connect(autocommit=True) as conn:
            manager = DocumentManager(PostgresDocumentRepository(conn))
            if args.list:
                return run_list(manager, console)
            return run_delete(manager, args, console, errors)
    except DocumentPipelineError as exc:
        errors.print(f"[red]Error:[/red] {escape(str(exc))}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        errors.print("Interrupted. Nothing was deleted unless the deletion had completed.")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())

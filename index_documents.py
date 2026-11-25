"""Index one PDF or DOCX file into PostgreSQL/pgvector.

Examples:
    python index_documents.py --file ./docs/example.pdf --strategy paragraph
    python index_documents.py --file ./docs/example.pdf --strategy overlap --chunk-size 1000 --overlap 200
    python index_documents.py --file ./docs/example.docx --strategy sentence --on-duplicate replace

Data flow: the document is extracted and chunked locally; each chunk's text is
sent to Google's Gemini API to generate its embedding. The original file is
not uploaded.

This script only parses arguments, renders output, and asks questions; the
pipeline itself lives in ``src.indexing_service``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt
from rich.table import Table

from src.chunking import SPLIT_STRATEGIES
from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from src.database import PostgresDocumentRepository, connect
from src.duplicate_detector import DuplicateCandidate
from src.embeddings import GeminiEmbedder
from src.exceptions import ChunkingValidationError, DocumentPipelineError
from src.indexing_service import (
    ChunkSettings,
    DuplicateAction,
    DuplicateDecision,
    DuplicatePolicy,
    DuplicateResolver,
    IndexingResult,
    IndexingService,
    IndexingStatus,
    PreparedDocument,
    resolve_chunk_settings,
)

EXIT_OK = 0
EXIT_FAILED = 1  # Errors, and a duplicate run that was cancelled.
EXIT_INTERRUPTED = 130

_EPILOG = """\
duplicate handling (--on-duplicate):
  ask      prompt for skip/replace/cancel (default; needs an interactive terminal)
  skip     leave the database unchanged (exit code 0)
  replace  replace the matching document and all its chunks
  cancel   stop without changes (exit code 1)

A file is a duplicate candidate when an indexed document has the same source
path, identical file bytes, or identical normalized extracted text.

Data flow: chunk text is sent to Google's Gemini API to generate embeddings.
"""


def _positive_int(value: str) -> int:
    number = _int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer (got {value!r})")
    return number


def _non_negative_int(value: str) -> int:
    number = _int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer (got {value!r})")
    return number


def _int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer (got {value!r})") from None


def _uuid(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a document UUID (got {value!r})") from None


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the single-file indexing CLI."""
    parser = argparse.ArgumentParser(
        prog="index_documents.py",
        description="Index one PDF or DOCX file: extract text, chunk it, embed the "
        "chunks with Gemini, and store them in PostgreSQL/pgvector.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--file", required=True, help="path to a .pdf or .docx file")
    parser.add_argument(
        "--strategy", required=True, choices=SPLIT_STRATEGIES, help="chunking strategy"
    )
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=None,
        metavar="N",
        help=f"maximum chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help=f"characters shared by consecutive chunks; 'overlap' strategy only "
        f"(default: {DEFAULT_OVERLAP}); must be smaller than --chunk-size",
    )
    parser.add_argument(
        "--on-duplicate",
        choices=[policy.value for policy in DuplicatePolicy],
        default=DuplicatePolicy.ASK.value,
        help="what to do if the file is already indexed (default: ask)",
    )
    parser.add_argument(
        "--replace-id",
        type=_uuid,
        default=None,
        metavar="UUID",
        help="with --on-duplicate replace: the document to replace when several match",
    )
    return parser


def parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, ChunkSettings]:
    """Parse and validate arguments. Exits with status 2 on invalid input."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.replace_id is not None and args.on_duplicate != DuplicatePolicy.REPLACE.value:
        parser.error("--replace-id can only be used with --on-duplicate replace")
    try:
        settings = resolve_chunk_settings(args.strategy, args.chunk_size, args.overlap)
    except ChunkingValidationError as exc:
        parser.error(str(exc))
    return args, settings


# --- Rendering ---------------------------------------------------------------


def _format_settings(strategy: str, chunk_size: int, overlap: int) -> str:
    text = f"{strategy}, size {chunk_size}"
    return f"{text}, overlap {overlap}" if strategy == "overlap" else text


def _timestamp(value: datetime) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M")


def describe_candidates(candidates: Sequence[DuplicateCandidate]) -> str:
    """Rich markup listing each candidate's identity, settings, and match reasons.

    One labelled line per field (rather than a wide table) stays readable at
    any terminal width and never splits IDs or paths.
    """
    blocks: list[str] = []
    for number, candidate in enumerate(candidates, start=1):
        doc = candidate.document
        reasons = ", ".join(reason.value for reason in candidate.reasons)
        blocks.append(
            f"  [bold][{number}][/bold] Document {doc.id}\n"
            f"      Match:     {reasons}\n"
            f"      File:      {escape(doc.filename)}\n"
            f"      Path:      {escape(doc.source_path)}\n"
            f"      Strategy:  {_format_settings(doc.split_strategy, doc.chunk_size, doc.overlap)}"
            f" ({doc.chunk_count} {_plural(doc.chunk_count, 'chunk')})\n"
            f"      Created:   {_timestamp(doc.created_at)}   "
            f"Updated: {_timestamp(doc.updated_at)}"
        )
    return "\n".join(blocks)


def _plural(count: int, noun: str) -> str:
    return noun if count == 1 else f"{noun}s"


def prompt_resolver(console: Console) -> DuplicateResolver:
    """Return a resolver that shows the candidates and asks skip/replace/cancel."""

    def resolve(
        prepared: PreparedDocument, candidates: Sequence[DuplicateCandidate]
    ) -> DuplicateDecision:
        count = len(candidates)
        console.print(
            f"[yellow]'{escape(prepared.filename)}' matches {count} indexed "
            f"{_plural(count, 'document')}:[/yellow]"
        )
        console.print(describe_candidates(candidates))
        same_source = next((c for c in candidates if c.is_same_source), None)
        new = prepared.settings
        if same_source is not None:
            console.print(
                f"'replace' re-indexes document {same_source.document.id} (same source path) "
                f"with {_format_settings(new.strategy, new.chunk_size, new.overlap)}."
            )
        try:
            action = Prompt.ask(
                "Action", choices=[a.value for a in DuplicateAction], console=console
            )
            if action != DuplicateAction.REPLACE.value:
                return DuplicateDecision(DuplicateAction(action))
            if same_source is not None or len(candidates) == 1:
                return DuplicateDecision(DuplicateAction.REPLACE)
            number = Prompt.ask(
                "Number of the document to replace",
                choices=[str(n) for n in range(1, len(candidates) + 1)],
                console=console,
            )
            return DuplicateDecision(
                DuplicateAction.REPLACE, candidates[int(number) - 1].document.id
            )
        except EOFError:
            return DuplicateDecision(DuplicateAction.CANCEL)

    return resolve


def render_result(console: Console, result: IndexingResult) -> int:
    """Print the outcome of an indexing run and return the exit code."""
    name = escape(result.filename)
    if result.status is IndexingStatus.SKIPPED:
        ids = ", ".join(str(c.document.id) for c in result.candidates)
        console.print(f"Skipped '{name}': already indexed as {ids}. No changes were made.")
        return EXIT_OK
    if result.status is IndexingStatus.CANCELLED:
        console.print(f"Cancelled '{name}': no changes were made.")
        return EXIT_FAILED

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold")
    summary.add_column(overflow="fold")
    status = (
        "indexed (new document)"
        if result.status is IndexingStatus.INDEXED
        else "replaced existing document"
    )
    settings = result.settings
    rows = [
        ("Status", f"[green]{status}[/green]"),
        ("File", name),
        ("Document ID", str(result.document_id)),
        ("Strategy", settings.strategy),
        ("Chunk size", f"{settings.chunk_size} characters"),
        ("Overlap", f"{settings.overlap} characters" if settings.strategy == "overlap" else "n/a"),
        ("Chunks", str(result.chunk_count)),
        ("Embeddings", str(result.embedding_count)),
        ("Elapsed", f"{result.elapsed_seconds:.2f} s"),
    ]
    if result.replaced is not None and result.replaced.source_path != str(result.source_path):
        rows.insert(3, ("Previous path", escape(result.replaced.source_path)))
    for label, value in rows:
        summary.add_row(label, value)
    console.print(summary)
    return EXIT_OK


# --- Entry point -------------------------------------------------------------


def stdin_is_interactive() -> bool:
    """True when stdin is a real terminal that a person can answer prompts in.

    On Windows the ``NUL`` device (``< NUL``, or ``</dev/null`` in Git Bash)
    reports ``isatty() == True``, so a console handle is also required there.
    """
    stdin = sys.stdin
    if stdin is None or not stdin.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(stdin.fileno())
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    except (AttributeError, OSError, ValueError):
        return False



def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args, settings = parse_args(argv)
    # Keep pypdf's warnings about slightly malformed (but readable) PDFs out of
    # normal output; real failures still surface as extraction errors.
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    # soft_wrap: never break messages (paths, IDs) across lines; tables still fit.
    console = Console(highlight=False, soft_wrap=True)
    errors = Console(stderr=True, highlight=False, soft_wrap=True)
    interactive = stdin_is_interactive()

    def progress(message: str) -> None:
        console.print(f"[dim]{escape(message)}...[/dim]")

    try:
        embedder = GeminiEmbedder(notify=progress)
        with connect(autocommit=True) as conn:
            service = IndexingService(PostgresDocumentRepository(conn), embedder)
            result = service.index_file(
                args.file,
                settings,
                on_duplicate=DuplicatePolicy(args.on_duplicate),
                replace_id=args.replace_id,
                resolver=prompt_resolver(console) if interactive else None,
                progress=progress,
            )
    except DocumentPipelineError as exc:
        errors.print(f"[red]Error:[/red] {escape(str(exc))}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        errors.print("Interrupted. Any unfinished database transaction was rolled back.")
        return EXIT_INTERRUPTED
    return render_result(console, result)


if __name__ == "__main__":
    sys.exit(main())

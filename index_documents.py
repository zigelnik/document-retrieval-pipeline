"""Index PDF and DOCX files into PostgreSQL/pgvector: one file or a whole folder.

Examples:
    python index_documents.py --file ./docs/example.pdf --strategy paragraph
    python index_documents.py --file ./docs/example.pdf --strategy overlap --chunk-size 1000 --overlap 200
    python index_documents.py --file ./docs/example.docx --strategy sentence --on-duplicate replace
    python index_documents.py --folder ./docs --strategy paragraph
    python index_documents.py --folder ./docs --recursive --strategy overlap --chunk-size 1000 --overlap 200
    python index_documents.py --folder ./docs --interactive

Data flow: documents are extracted and chunked locally; each chunk's text is
sent to Google's Gemini API to generate its embedding. The original files are
not uploaded.

This script only parses arguments, renders output, and asks questions; the
pipeline lives in ``src.indexing_service`` (one file) and
``src.folder_indexing`` (discovery and per-file batch processing, which calls
the same indexing service for every file).
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from src.chunking import SPLIT_STRATEGIES
from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from src.database import PostgresDocumentRepository, connect
from src.duplicate_detector import DuplicateCandidate
from src.embeddings import GeminiEmbedder
from src.exceptions import ChunkingValidationError, DocumentPipelineError
from src.folder_indexing import (
    BatchSummary,
    FileOutcome,
    FileStatus,
    FolderIndexer,
    FolderScan,
    discover_documents,
)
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
from src.terminal import (
    document_id_argument,
    format_settings,
    format_timestamp,
    plural,
    stdin_is_interactive,
)

EXIT_OK = 0
EXIT_FAILED = 1  # Errors, a cancelled run, and a folder run with any failed file.
EXIT_INTERRUPTED = 130

_EPILOG = """\
duplicate handling (--on-duplicate):
  ask      prompt for skip/replace/cancel (default; needs an interactive terminal)
  skip     leave the database unchanged (exit code 0)
  replace  replace the matching document and all its chunks
  cancel   stop without changes (exit code 1); in folder mode, stops the batch

A file is a duplicate candidate when an indexed document has the same source
path, identical file bytes, or identical normalized extracted text.

folder mode (--folder): only .pdf and .docx files are indexed; other files are
counted as ignored. Each file is indexed independently in its own transaction,
so one failed file does not stop the others. With --interactive, choose the
files by number and one strategy and chunk settings for the whole batch;
--strategy, --chunk-size, and --overlap then act as the prompt defaults.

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


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the indexing CLI."""
    parser = argparse.ArgumentParser(
        prog="index_documents.py",
        description="Index PDF and DOCX files: extract text, chunk it, embed the "
        "chunks with Gemini, and store them in PostgreSQL/pgvector.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="path to one .pdf or .docx file")
    source.add_argument(
        "--folder", metavar="DIR", help="index every .pdf and .docx file in this folder"
    )
    parser.add_argument(
        "--recursive", action="store_true", help="with --folder: include subfolders"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="with --folder: choose files, strategy, and chunk settings at prompts",
    )
    parser.add_argument(
        "--strategy",
        choices=SPLIT_STRATEGIES,
        default=None,
        help="chunking strategy (required, except with --interactive)",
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
        help="what to do if a file is already indexed (default: ask)",
    )
    parser.add_argument(
        "--replace-id",
        type=document_id_argument,
        default=None,
        metavar="UUID",
        help="with --file and --on-duplicate replace: the document to replace when "
        "several match",
    )
    return parser


def parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, ChunkSettings | None]:
    """Parse and validate arguments. Exits with status 2 on invalid input.

    Returns the arguments and the validated chunk settings. The settings are
    ``None`` only in interactive folder mode without ``--strategy``, where
    they are chosen at the prompts.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.folder is None:
        for flag, used in (("--recursive", args.recursive), ("--interactive", args.interactive)):
            if used:
                parser.error(f"{flag} can only be used with --folder")
    if args.replace_id is not None:
        if args.folder is not None:
            parser.error("--replace-id can only be used with --file")
        if args.on_duplicate != DuplicatePolicy.REPLACE.value:
            parser.error("--replace-id can only be used with --on-duplicate replace")
    if args.strategy is None:
        if args.interactive:
            return args, None
        parser.error(
            "the following arguments are required: --strategy "
            "(or use --folder with --interactive to choose it at a prompt)"
        )
    try:
        settings = resolve_chunk_settings(args.strategy, args.chunk_size, args.overlap)
    except ChunkingValidationError as exc:
        parser.error(str(exc))
    return args, settings


# --- Rendering: single file and duplicates -------------------------------------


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
            f"      Strategy:  {format_settings(doc.split_strategy, doc.chunk_size, doc.overlap)}"
            f" ({doc.chunk_count} {plural(doc.chunk_count, 'chunk')})\n"
            f"      Created:   {format_timestamp(doc.created_at)}   "
            f"Updated: {format_timestamp(doc.updated_at)}"
        )
    return "\n".join(blocks)


def prompt_resolver(console: Console) -> DuplicateResolver:
    """Return a resolver that shows the candidates and asks skip/replace/cancel."""

    def resolve(
        prepared: PreparedDocument, candidates: Sequence[DuplicateCandidate]
    ) -> DuplicateDecision:
        count = len(candidates)
        console.print(
            f"[yellow]'{escape(prepared.filename)}' matches {count} indexed "
            f"{plural(count, 'document')}:[/yellow]"
        )
        console.print(describe_candidates(candidates))
        same_source = next((c for c in candidates if c.is_same_source), None)
        new = prepared.settings
        if same_source is not None:
            console.print(
                f"'replace' re-indexes document {same_source.document.id} (same source path) "
                f"with {format_settings(new.strategy, new.chunk_size, new.overlap)}."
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
    """Print the outcome of a single-file indexing run and return the exit code."""
    name = escape(result.filename)
    if result.status is IndexingStatus.SKIPPED:
        console.print(f"Skipped '{name}': already indexed as {_candidate_ids(result)}. "
                      "No changes were made.")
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


def _candidate_ids(result: IndexingResult) -> str:
    return ", ".join(str(c.document.id) for c in result.candidates)


# --- Folder mode: discovery, interactive selection, and batch output -------------


def render_scan(console: Console, scan: FolderScan) -> None:
    """Print what the folder scan found (supported, ignored, unreadable)."""
    where = "including subfolders" if scan.recursive else "top level only"
    found = len(scan.documents)
    ignored = len(scan.ignored)
    ignored_text = (
        f"; ignored {ignored} other {plural(ignored, 'file')}" if ignored else ""
    )
    if found:
        console.print(
            f"Found {found} PDF/DOCX {plural(found, 'file')} in {escape(str(scan.folder))} "
            f"({where}){ignored_text}."
        )
    else:
        hint = "" if scan.recursive else " Use --recursive to include subfolders."
        console.print(
            f"No PDF or DOCX files found in {escape(str(scan.folder))} ({where})"
            f"{ignored_text}. Nothing to index.{hint}"
        )
    if scan.unreadable_folders:
        count = len(scan.unreadable_folders)
        console.print(
            f"[yellow]Warning:[/yellow] {count} {plural(count, 'subfolder')} could not be "
            f"read and {'was' if count == 1 else 'were'} skipped: "
            + ", ".join(escape(scan.relative(p)) for p in scan.unreadable_folders)
        )


def render_file_table(console: Console, scan: FolderScan) -> None:
    """Print the discovered files as a numbered table for selection."""
    table = Table(title="Discovered files", title_justify="left")
    table.add_column("#", justify="right")
    table.add_column("File", overflow="fold")
    table.add_column("Type")
    table.add_column("Size", justify="right", no_wrap=True)
    for number, path in enumerate(scan.documents, start=1):
        table.add_row(
            str(number),
            escape(scan.relative(path)),
            path.suffix.lower().lstrip("."),
            _file_size(path),
        )
    console.print(table)


def _file_size(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        return "?"
    return f"{size / 1024:.1f} KB" if size >= 1024 else f"{size} B"


_SELECTION_TOKEN = re.compile(r"^(\d+)(?:-(\d+))?$")


def parse_selection(text: str, count: int) -> list[int]:
    """Parse a file selection like ``1,3,5-7`` or ``all`` into 0-based indexes.

    Numbers are 1-based, separated by commas and/or spaces; ``a-b`` is an
    inclusive range. The result is sorted and has no repeats.

    Raises:
        ValueError: With a message to show the user, if the text is invalid.
    """
    cleaned = text.strip().lower()
    if cleaned in ("all", "*"):
        return list(range(count))
    tokens = [token for token in re.split(r"[\s,]+", cleaned) if token]
    if not tokens:
        raise ValueError("Enter at least one file number, or 'all'.")
    chosen: set[int] = set()
    for token in tokens:
        match = _SELECTION_TOKEN.match(token)
        if match is None:
            raise ValueError(
                f"'{token}' is not a file number or range. Use numbers like 1,3,5-7, or 'all'."
            )
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) else first
        if first > last:
            raise ValueError(f"Range '{token}' is backwards; write it as {last}-{first}.")
        if first < 1 or last > count:
            raise ValueError(f"'{token}' is out of range; choose numbers from 1 to {count}.")
        chosen.update(range(first - 1, last))
    return sorted(chosen)


def prompt_chunk_settings(
    console: Console, args: argparse.Namespace, defaults: ChunkSettings | None
) -> ChunkSettings:
    """Ask for one strategy and chunk settings until they are valid.

    Defaults come from ``--strategy``/``--chunk-size``/``--overlap`` when given.

    Raises:
        EOFError: If input ends at a prompt.
    """
    while True:
        strategy = Prompt.ask(
            "Chunking strategy",
            choices=list(SPLIT_STRATEGIES),
            default=defaults.strategy if defaults else None,
            console=console,
        )
        chunk_size = IntPrompt.ask(
            "Chunk size in characters",
            default=args.chunk_size if args.chunk_size is not None else DEFAULT_CHUNK_SIZE,
            console=console,
        )
        overlap = None
        if strategy == "overlap":
            overlap = IntPrompt.ask(
                "Overlap in characters (smaller than the chunk size)",
                default=args.overlap if args.overlap is not None else DEFAULT_OVERLAP,
                console=console,
            )
        try:
            return resolve_chunk_settings(strategy, chunk_size, overlap)
        except ChunkingValidationError as exc:
            console.print(f"[red]{escape(str(exc))}[/red] Please choose again.")


def choose_batch(
    console: Console,
    scan: FolderScan,
    args: argparse.Namespace,
    defaults: ChunkSettings | None,
) -> tuple[list[Path], ChunkSettings] | None:
    """Interactive mode: choose files, then one shared strategy and settings.

    Returns the chosen files and settings, or ``None`` if the user declined
    at the final confirmation or input ended.
    """
    render_file_table(console, scan)
    count = len(scan.documents)
    try:
        while True:
            answer = Prompt.ask(
                "Files to index (numbers like 1,3,5-7, or 'all')",
                default="all",
                console=console,
            )
            try:
                indexes = parse_selection(answer, count)
                break
            except ValueError as exc:
                console.print(f"[red]{escape(str(exc))}[/red]")
        files = [scan.documents[index] for index in indexes]
        settings = prompt_chunk_settings(console, args, defaults)
        described = format_settings(settings.strategy, settings.chunk_size, settings.overlap)
        confirmed = Confirm.ask(
            f"Index {len(files)} of {count} {plural(count, 'file')} with {described}? "
            "Chunk text is sent to Google's Gemini API for embedding",
            default=True,
            console=console,
        )
    except EOFError:
        return None
    return (files, settings) if confirmed else None


def _outcome_line(outcome: FileOutcome) -> str:
    """One-line Rich markup describing a finished file."""
    result = outcome.result
    if outcome.status is FileStatus.FAILED:
        return f"[red]failed[/red]: {escape(outcome.error or 'unknown error')}"
    assert result is not None
    if outcome.status is FileStatus.SKIPPED:
        return f"[yellow]skipped[/yellow]: already indexed as {_candidate_ids(result)}"
    if outcome.status is FileStatus.CANCELLED:
        return "cancelled: no changes were made; stopping the batch"
    verb = "indexed" if result.status is IndexingStatus.INDEXED else "replaced"
    return (
        f"[green]{verb}[/green]: {result.chunk_count} "
        f"{plural(result.chunk_count, 'chunk')}, document {result.document_id} "
        f"({outcome.elapsed_seconds:.2f} s)"
    )


def batch_callbacks(
    console: Console, scan: FolderScan
) -> tuple[Callable[[int, int, Path], None], Callable[[FileOutcome], None]]:
    """Return ``(on_file_start, on_file_done)`` callbacks that print live progress."""

    def on_start(position: int, total: int, path: Path) -> None:
        console.print(f"[bold]{escape(f'[{position}/{total}]')}[/bold] {escape(scan.relative(path))}")

    def on_done(outcome: FileOutcome) -> None:
        console.print(f"    {_outcome_line(outcome)}")

    return on_start, on_done


_STATUS_LABELS = {
    FileStatus.SUCCEEDED: "[green]succeeded[/green]",
    FileStatus.SKIPPED: "[yellow]skipped[/yellow]",
    FileStatus.FAILED: "[red]failed[/red]",
    FileStatus.CANCELLED: "cancelled",
}


def render_batch_summary(console: Console, scan: FolderScan, summary: BatchSummary) -> int:
    """Print the per-file table and totals of a folder run; return the exit code."""
    table = Table(title="Batch summary", title_justify="left")
    table.add_column("#", justify="right")
    table.add_column("File", overflow="fold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Chunks", justify="right")
    table.add_column("Time", justify="right", no_wrap=True)
    table.add_column("Details", overflow="fold")
    number = 0
    for outcome in summary.outcomes:
        number += 1
        result = outcome.result
        if outcome.status is FileStatus.FAILED:
            details = escape(outcome.error or "")
        elif outcome.status is FileStatus.SKIPPED and result is not None:
            details = f"already indexed as {_candidate_ids(result)}"
        elif outcome.status is FileStatus.SUCCEEDED and result is not None:
            verb = "new document" if result.status is IndexingStatus.INDEXED else "replaced"
            details = f"{verb} {result.document_id}"
        else:
            details = "no changes were made"
        table.add_row(
            str(number),
            escape(scan.relative(outcome.path)),
            _STATUS_LABELS[outcome.status],
            str(result.chunk_count) if result and outcome.status is FileStatus.SUCCEEDED else "",
            f"{outcome.elapsed_seconds:.2f} s",
            details,
        )
    if summary.interrupted_path is not None:
        number += 1
        table.add_row(
            str(number), escape(scan.relative(summary.interrupted_path)), "interrupted", "", "",
            "unfinished transaction rolled back",
        )
    for path in summary.not_processed:
        number += 1
        table.add_row(str(number), escape(scan.relative(path)), "not processed", "", "", "")
    if number:
        console.print()
        console.print(table)

    replaced = sum(
        1
        for o in summary.outcomes
        if o.result is not None and o.result.status is IndexingStatus.REPLACED
    )
    succeeded = f"{summary.succeeded}"
    if summary.succeeded:
        succeeded += f" ({summary.succeeded - replaced} indexed, {replaced} replaced)"
    totals = Table.grid(padding=(0, 2))
    totals.add_column(style="bold")
    totals.add_column()
    totals.add_row("Succeeded", succeeded)
    totals.add_row("Skipped", str(summary.skipped))
    totals.add_row("Failed", str(summary.failed))
    totals.add_row("Ignored", f"{summary.ignored_count} (not PDF/DOCX)")
    not_processed = len(summary.not_processed) + (1 if summary.interrupted else 0)
    if not_processed:
        totals.add_row("Not processed", str(not_processed))
    totals.add_row("Elapsed", f"{summary.elapsed_seconds:.2f} s")
    console.print(totals)

    if summary.interrupted:
        console.print(
            f"Interrupted during '{escape(scan.relative(summary.interrupted_path))}': any "
            "unfinished database transaction was rolled back."
        )
        return EXIT_INTERRUPTED
    if summary.cancelled:
        remaining = len(summary.not_processed)
        console.print(
            f"Batch cancelled: the remaining {remaining} {plural(remaining, 'file')} "
            f"{'was' if remaining == 1 else 'were'} not processed."
        )
        return EXIT_FAILED
    return EXIT_FAILED if summary.failed else EXIT_OK


def run_folder(
    args: argparse.Namespace,
    settings: ChunkSettings | None,
    console: Console,
    errors: Console,
) -> int:
    """Folder mode: discover, optionally select interactively, and index each file."""
    interactive = stdin_is_interactive()
    if args.interactive and not interactive:
        errors.print(
            "[red]Error:[/red] --interactive needs an interactive terminal to ask in. "
            "Run without --interactive and give --strategy instead."
        )
        return EXIT_FAILED

    def progress(message: str) -> None:
        console.print(f"    [dim]{escape(message)}...[/dim]")

    try:
        scan = discover_documents(args.folder, recursive=args.recursive)
        render_scan(console, scan)
        if not scan.documents:
            return EXIT_OK

        embedder = GeminiEmbedder(notify=progress)
        with connect(autocommit=True) as conn:
            service = IndexingService(PostgresDocumentRepository(conn), embedder)
            files: Sequence[Path] = scan.documents
            if args.interactive:
                chosen = choose_batch(console, scan, args, settings)
                if chosen is None:
                    console.print("Cancelled: no files were indexed.")
                    return EXIT_FAILED
                files, settings = chosen
            assert settings is not None
            described = format_settings(settings.strategy, settings.chunk_size, settings.overlap)
            console.print(
                f"Indexing {len(files)} {plural(len(files), 'file')} with {described}.\n"
            )
            on_start, on_done = batch_callbacks(console, scan)
            summary = FolderIndexer(service).run(
                files,
                settings,
                on_duplicate=DuplicatePolicy(args.on_duplicate),
                resolver=prompt_resolver(console) if interactive else None,
                progress=progress,
                on_file_start=on_start,
                on_file_done=on_done,
                ignored_count=len(scan.ignored),
            )
    except DocumentPipelineError as exc:
        errors.print(f"[red]Error:[/red] {escape(str(exc))}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        errors.print("Interrupted. Any unfinished database transaction was rolled back.")
        return EXIT_INTERRUPTED
    return render_batch_summary(console, scan, summary)


# --- Entry point -------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args, settings = parse_args(argv)
    # Keep pypdf's warnings about slightly malformed (but readable) PDFs out of
    # normal output; real failures still surface as extraction errors.
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    # soft_wrap: never break messages (paths, IDs) across lines; tables still fit.
    console = Console(highlight=False, soft_wrap=True)
    errors = Console(stderr=True, highlight=False, soft_wrap=True)

    if args.folder is not None:
        return run_folder(args, settings, console, errors)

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

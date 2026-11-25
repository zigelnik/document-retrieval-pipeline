"""Semantic search across all indexed document chunks.

Examples:
    python search.py --query "login issue"
    python search.py --query "How do I reset a password?" --top-k 10
    python search.py --query "VPN connection failure" --filename troubleshooting.docx

Data flow: the query text is sent to Google's Gemini API to generate its
embedding; the search itself runs in the local PostgreSQL/pgvector database.

This script only parses arguments and renders output; the search logic lives
in ``src.search_service`` and the SQL in ``src.database``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from src.config import DEFAULT_TOP_K, MAX_TOP_K
from src.database import PostgresDocumentRepository, connect
from src.embeddings import GeminiEmbedder
from src.exceptions import DocumentPipelineError, SearchValidationError
from src.models import SearchResult
from src.search_service import (
    SearchResponse,
    SearchService,
    validate_filename,
    validate_query,
    validate_top_k,
)

EXIT_OK = 0  # Results found, or nothing to search (helpful message printed).
EXIT_FAILED = 1
EXIT_INTERRUPTED = 130

_EPILOG = """\
Results are ranked by cosine similarity (1 - cosine distance) between the
query embedding and each chunk embedding: higher is closer, 1 is the maximum.
No similarity threshold is applied, so the top results are the nearest chunks,
not a guarantee of relevance.

Data flow: the query text is sent to Google's Gemini API to generate its embedding.
"""


def _argument_type(validator):
    """Wrap a service validator as an argparse ``type`` (usage error on failure)."""

    def convert(value: str):
        try:
            return validator(value)
        except SearchValidationError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None

    return convert


def _top_k(value: str) -> int:
    # One message for non-integers and out-of-range values; argparse already
    # prefixes it with "argument --top-k:".
    message = f"must be an integer from 1 to {MAX_TOP_K} (got {value!r})"
    try:
        return validate_top_k(int(value))
    except (ValueError, SearchValidationError):
        raise argparse.ArgumentTypeError(message) from None


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the search CLI."""
    parser = argparse.ArgumentParser(
        prog="search.py",
        description="Semantic search across all indexed document chunks: embed the query "
        "with Gemini and return the most similar chunks from PostgreSQL/pgvector.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query", required=True, type=_argument_type(validate_query), help="text to search for"
    )
    parser.add_argument(
        "--top-k",
        type=_top_k,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"number of results, 1-{MAX_TOP_K} (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--filename",
        type=_argument_type(validate_filename),
        default=None,
        metavar="NAME",
        help="only search chunks of documents with this stored filename "
        "(case-insensitive exact match, e.g. guide.pdf)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate arguments. Exits with status 2 on invalid input."""
    return build_parser().parse_args(argv)


# --- Rendering ---------------------------------------------------------------


def _plural(count: int, noun: str) -> str:
    return noun if count == 1 else f"{noun}s"


def _location(result: SearchResult) -> str:
    page = f", page {result.page_number}" if result.page_number is not None else ""
    return f"{escape(result.filename)}{page}"


def render_result(console: Console, rank: int, result: SearchResult) -> None:
    """Print one ranked result: score, identifiers, and the chunk text."""
    console.print(
        f"[bold]#{rank}[/bold]  similarity [bold cyan]{result.cosine_similarity:.4f}[/bold cyan]"
        f"  {_location(result)}"
    )
    console.print(
        f"    Document {result.document_id}  |  chunk {result.chunk_index} "
        f"(id {result.chunk_id})  |  strategy {result.split_strategy}"
    )
    # Text() renders the chunk literally: brackets in documents are not markup.
    # soft_wrap=False overrides the console default for this panel only: with
    # soft wrapping on, Rich crops panel lines wider than the terminal instead
    # of wrapping them, which would silently hide part of the chunk text.
    console.print(
        Panel(Text(result.chunk_text), border_style="dim", padding=(0, 1)), soft_wrap=False
    )
    console.print()


def render_response(console: Console, response: SearchResponse) -> int:
    """Print the search outcome and return the exit code."""
    scope = response.scope
    if not response.results:
        if response.filename is not None:
            console.print(
                f"No indexed chunks have the filename '{escape(response.filename)}'. "
                "Check the spelling, or run without --filename to search all documents."
            )
        else:
            console.print(
                "No documents are indexed yet, so there is nothing to search. Index one "
                "first, for example: python index_documents.py --file PATH --strategy paragraph"
            )
        return EXIT_OK

    count = len(response.results)
    where = (
        f" in '{escape(response.filename)}'" if response.filename is not None else ""
    )
    console.print(
        f"{count} {_plural(count, 'result')} for [bold]\"{escape(response.query)}\"[/bold]"
        f"{where} (top-k {response.top_k}; searched {scope.chunk_count} "
        f"{_plural(scope.chunk_count, 'chunk')} in {scope.document_count} "
        f"{_plural(scope.document_count, 'document')})"
    )
    console.print()
    for rank, result in enumerate(response.results, start=1):
        render_result(console, rank, result)
    console.print(
        f"[dim]Elapsed {response.elapsed_seconds:.2f} s. Similarity is 1 - cosine distance "
        "(higher is closer); results are the nearest chunks, not a guarantee of "
        "relevance.[/dim]"
    )
    return EXIT_OK


# --- Entry point -------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = parse_args(argv)
    console = Console(highlight=False, soft_wrap=True)
    errors = Console(stderr=True, highlight=False, soft_wrap=True)

    try:
        # Rate-limit waits go to stderr, keeping stdout for the results.
        embedder = GeminiEmbedder(
            notify=lambda message: errors.print(f"[dim]{escape(message)}...[/dim]")
        )
        with connect(autocommit=True) as conn:
            service = SearchService(PostgresDocumentRepository(conn), embedder)
            response = service.search(args.query, args.top_k, filename=args.filename)
    except DocumentPipelineError as exc:
        errors.print(f"[red]Error:[/red] {escape(str(exc))}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        errors.print("Interrupted.")
        return EXIT_INTERRUPTED
    return render_response(console, response)


if __name__ == "__main__":
    sys.exit(main())

"""Preview chunking settings locally, before spending Gemini quota.

Extracts and chunks a PDF/DOCX exactly as index_documents.py does, but never
calls Gemini and never touches the database.

Usage (from the project root):
    python tests\\tal\\preview_chunks.py FILE
    python tests\\tal\\preview_chunks.py FILE --sizes 600 1000 1500
    python tests\\tal\\preview_chunks.py FILE --find "bitwise AND" --strategy sentence --size 600
    python tests\\tal\\preview_chunks.py FILE --show 3 --strategy paragraph --size 1000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from src.chunking import SPLIT_STRATEGIES, chunk_document  # noqa: E402
from src.embeddings import token_upper_bound  # noqa: E402
from src.extractors import extract_document  # noqa: E402

DAILY_QUOTA = 1000  # Free tier: embedded texts per day.
PER_MINUTE = 100  # Free tier: embedded texts per minute.
SECONDS_PER_CHUNK = 0.57  # Observed on the free tier (Milestone 4 indexing runs).


def overlap_for(strategy: str, size: int, overlap: int | None) -> int:
    if strategy != "overlap":
        return 0
    return overlap if overlap is not None else min(200, size // 5)


def summary(doc, strategies, sizes, overlap) -> None:
    pages = len({s.page_number for s in doc.segments if s.page_number})
    print(f"{doc.source_path.name}: {len(doc.text):,} characters"
          + (f", {pages} pages with text" if pages else ""))
    print(f"\n{'strategy':<10}{'size':>6}{'ovl':>5}{'chunks':>8}{'avg':>6}{'min':>6}{'max':>6}"
          f"{'fill':>6}{'tok?':>6}{'quota/day':>11}{'est. time':>11}")
    for strategy in strategies:
        for size in sizes:
            ovl = overlap_for(strategy, size, overlap)
            if ovl >= size:
                continue
            chunks = chunk_document(doc, strategy, size, ovl)
            lengths = [len(c.text) for c in chunks]
            risky = sum(token_upper_bound(c.text) > 2048 for c in chunks)
            n = len(chunks)
            minutes = n * SECONDS_PER_CHUNK / 60
            print(f"{strategy:<10}{size:>6}{ovl:>5}{n:>8}{sum(lengths) // n:>6}{min(lengths):>6}"
                  f"{max(lengths):>6}{sum(lengths) / n / size:>6.0%}{risky:>6}"
                  f"{n / DAILY_QUOTA:>10.0%} {minutes:>7.1f} min")
    print("\nfill = average chunk length / size (low: the text has many short units)."
          "\ntok? = chunks long enough to need a Gemini token count before embedding."
          f"\nquota/day = share of the free tier's {DAILY_QUOTA:,} texts/day for one indexing run"
          f" ({PER_MINUTE}/minute also applies, hence the time estimate).")


def show(chunks, indexes, phrase: str | None) -> None:
    for i in indexes:
        c = chunks[i]
        page = f", page {c.page_number}" if c.page_number else ""
        print(f"\n--- chunk {c.index}{page}, {len(c.text)} characters ---")
        print(c.text)
    if phrase is not None and not indexes:
        print(f"\n'{phrase}' was not found in any chunk (the search is case-insensitive).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview chunking without calling Gemini.")
    parser.add_argument("file")
    parser.add_argument("--strategy", choices=SPLIT_STRATEGIES, help="limit to one strategy")
    parser.add_argument("--sizes", type=int, nargs="+", default=[400, 600, 800, 1000, 1500, 2000])
    parser.add_argument("--size", type=int, help="one chunk size (for --show/--find)")
    parser.add_argument("--overlap", type=int, help="overlap for the overlap strategy (default 20%%, max 200)")
    parser.add_argument("--show", type=int, metavar="N", help="print the first N chunks")
    parser.add_argument("--find", metavar="TEXT", help="print the chunks containing TEXT")
    args = parser.parse_args()

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    doc = extract_document(args.file)
    strategies = [args.strategy] if args.strategy else list(SPLIT_STRATEGIES)
    sizes = [args.size] if args.size else args.sizes

    if args.show is None and args.find is None:
        summary(doc, strategies, sizes, args.overlap)
        return 0
    if len(strategies) != 1 or len(sizes) != 1:
        parser.error("--show and --find need one --strategy and one --size")
    strategy, size = strategies[0], sizes[0]
    chunks = chunk_document(doc, strategy, size, overlap_for(strategy, size, args.overlap))
    print(f"{strategy} / {size}: {len(chunks)} chunks")
    if args.find is not None:
        needle = args.find.casefold()
        show(chunks, [i for i, c in enumerate(chunks) if needle in c.text.casefold()], args.find)
    else:
        show(chunks, range(min(args.show, len(chunks))), None)
    return 0


if __name__ == "__main__":
    sys.exit(main())

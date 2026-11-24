"""Opt-in known-answer search evaluation with the real Gemini API and database.

Indexes the synthetic corpus in ``tests/fixtures/search_corpus`` (one PDF and
three DOCX files, 12 chunks with ``paragraph`` / 200 characters) and checks
that each paraphrased query below ranks the expected section first. The
queries avoid the documents' key terms, so a hit needs semantic matching,
not keyword overlap.

Requires ``RUN_LIVE_GEMINI_TESTS=1``, ``GEMINI_API_KEY``, and the Docker
Compose database. The corpus is indexed into private temporary copies of the
tables (``isolated_db_conn``), so existing documents are neither searched nor
changed. Sends the corpus chunks and the queries to Google's Gemini API
(about 12 requests).

    RUN_LIVE_GEMINI_TESTS=1 pytest tests/test_search_live.py -v -s
"""

from __future__ import annotations

import os

import psycopg
import pytest

from src.config import get_gemini_api_key
from src.database import PostgresDocumentRepository
from src.embeddings import GeminiEmbedder
from src.exceptions import ConfigurationError
from src.indexing_service import ChunkSettings, IndexingService
from src.search_service import SearchService
from tests.fixtures.generate_fixtures import SEARCH_CORPUS_DIR

pytestmark = [pytest.mark.live_gemini, pytest.mark.integration]

CORPUS_SETTINGS = ChunkSettings("paragraph", 200, 0)

# (query, expected filename, phrase in the expected chunk)
KNOWN_ANSWERS: list[tuple[str, str, str]] = [
    ("I typed the wrong password too many times and now I can't get in",
     "it_security_policy.pdf", "Account Lockout"),
    ("How long does a new password have to be?",
     "it_security_policy.pdf", "Password Policy"),
    ("My phone with the login code app was stolen",
     "it_security_policy.pdf", "Multi-factor Authentication"),
    ("remote connection to the company network keeps disconnecting",
     "remote_work_guide.docx", "Connecting Securely"),
    ("Will the company pay for a desk chair for my home?",
     "remote_work_guide.docx", "Home Office Equipment"),
    ("How do I get my money back after a business trip?",
     "travel_expense_policy.docx", "Claiming Expenses"),
    ("How much can I spend on food while travelling?",
     "travel_expense_policy.docx", "Meal Allowance"),
    ("Can I bring a guest into the building?",
     "office_facilities.docx", "Building Access"),
    ("Where can I charge my electric car?",
     "office_facilities.docx", "Parking"),
]


@pytest.fixture
def embedder() -> GeminiEmbedder:
    if os.environ.get("RUN_LIVE_GEMINI_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_GEMINI_TESTS=1 to run live Gemini API tests.")
    try:
        get_gemini_api_key()
    except ConfigurationError:
        pytest.skip("GEMINI_API_KEY is not configured.")
    return GeminiEmbedder()


def test_live_known_answer_queries_rank_expected_section_first(
    embedder: GeminiEmbedder, isolated_db_conn: psycopg.Connection
) -> None:
    repo = PostgresDocumentRepository(isolated_db_conn)
    indexer = IndexingService(repo, embedder)
    files = sorted(SEARCH_CORPUS_DIR.iterdir())
    assert len(files) == 4
    total_chunks = sum(indexer.index_file(path, CORPUS_SETTINGS).chunk_count for path in files)
    assert total_chunks == 12

    service = SearchService(repo, embedder)
    misses: list[str] = []
    print()
    for query, expected_file, expected_phrase in KNOWN_ANSWERS:
        response = service.search(query, top_k=3)
        assert response.scope.chunk_count == total_chunks
        top = response.results[0]
        rank = next(
            (
                i
                for i, r in enumerate(response.results, start=1)
                if r.filename == expected_file and expected_phrase in r.chunk_text
            ),
            None,
        )
        heading = top.chunk_text.splitlines()[0]
        print(
            f"  rank {rank or '>3'}  {top.cosine_similarity:.4f}  "
            f"{top.filename} / {heading!r}  <- {query!r}"
        )
        if rank != 1:
            misses.append(f"{query!r}: expected {expected_file} / {expected_phrase!r}, "
                          f"got {top.filename} / {heading!r}")

    assert not misses, "Known-answer misses:\n" + "\n".join(misses)

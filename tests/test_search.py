"""Tests for semantic search: request validation and the search service.

Unit tests use a fake embedder and store: no network and no database.
"""

from __future__ import annotations

import math
from uuid import uuid4

import pytest

from src.config import DEFAULT_TOP_K, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, MAX_TOP_K
from src.embeddings import DOCUMENT_TASK_TYPE, QUERY_TASK_TYPE
from src.exceptions import (
    ConfigurationError,
    DatabaseOperationError,
    EmbeddingError,
    SearchValidationError,
)
from src.models import SearchScope
from src.search_service import (
    SearchService,
    validate_filename,
    validate_query,
    validate_top_k,
)
from tests.fakes import FakeEmbedder, FakeSearchStore, fake_vector, make_search_result
from tests.test_embeddings import make_embedder


def _results(count: int) -> list:
    document_id = uuid4()
    return [
        make_search_result(
            chunk_id=i + 1, document_id=document_id, chunk_index=i,
            cosine_similarity=1.0 - i / 10,
        )
        for i in range(count)
    ]


# --- Validation ------------------------------------------------------------------


def test_validate_query_strips_whitespace() -> None:
    assert validate_query("  reset password \n") == "reset password"


@pytest.mark.parametrize("query", ["", "   ", "\n\t", None, 42])
def test_validate_query_rejects_empty_or_non_text(query: object) -> None:
    with pytest.raises(SearchValidationError, match="query"):
        validate_query(query)


@pytest.mark.parametrize("top_k", [1, DEFAULT_TOP_K, MAX_TOP_K])
def test_validate_top_k_accepts_range(top_k: int) -> None:
    assert validate_top_k(top_k) == top_k


@pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1, True, 5.0, "5", None])
def test_validate_top_k_rejects_out_of_range_or_non_integer(top_k: object) -> None:
    with pytest.raises(SearchValidationError, match="from 1 to 100"):
        validate_top_k(top_k)


def test_validate_filename() -> None:
    assert validate_filename(None) is None
    assert validate_filename("  guide.pdf ") == "guide.pdf"
    for bad in ("", "   ", 7):
        with pytest.raises(SearchValidationError, match="filename filter is empty"):
            validate_filename(bad)


def test_default_and_maximum_top_k_match_spec() -> None:
    assert (DEFAULT_TOP_K, MAX_TOP_K) == (5, 100)


# --- Service (fake embedder and store) ----------------------------------------------


def test_search_embeds_query_and_returns_store_ranking() -> None:
    results = _results(3)
    store, embedder = FakeSearchStore(results), FakeEmbedder()

    response = SearchService(store, embedder).search("  How do I reset my password?  ")

    assert embedder.query_calls == ["How do I reset my password?"]
    assert embedder.calls == []  # never the document embedding path
    [call] = store.search_calls
    assert call == {
        "query_embedding": fake_vector("How do I reset my password?"),
        "top_k": DEFAULT_TOP_K,
        "embedding_model": EMBEDDING_MODEL,
        "filename": None,
    }
    assert store.count_calls == [(EMBEDDING_MODEL, None)]
    assert response.query == "How do I reset my password?"
    assert response.results == tuple(results)
    assert response.top_k == 5
    assert response.scope == SearchScope(chunk_count=3, document_count=1)


def test_search_passes_top_k_and_filename_to_store() -> None:
    store = FakeSearchStore(_results(10))

    response = SearchService(store, FakeEmbedder()).search(
        "vpn", top_k=MAX_TOP_K, filename=" guide.pdf "
    )

    assert store.count_calls == [(EMBEDDING_MODEL, "guide.pdf")]
    assert store.search_calls[0]["top_k"] == MAX_TOP_K
    assert store.search_calls[0]["filename"] == "guide.pdf"
    assert response.filename == "guide.pdf"


@pytest.mark.parametrize("filename", [None, "missing.docx"])
def test_nothing_in_scope_returns_empty_without_calling_gemini(filename: str | None) -> None:
    store = FakeSearchStore(scope=SearchScope(0, 0))
    embedder = FakeEmbedder()

    response = SearchService(store, embedder).search("anything", filename=filename)

    assert response.results == ()
    assert response.scope == SearchScope(0, 0)
    assert response.filename == filename
    assert embedder.query_calls == []
    assert store.search_calls == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"query": "   "}, "query is empty"),
        ({"query": "vpn", "top_k": 0}, "from 1 to 100"),
        ({"query": "vpn", "top_k": 101}, "from 1 to 100"),
        ({"query": "vpn", "filename": ""}, "filename filter is empty"),
    ],
)
def test_invalid_request_fails_before_any_io(kwargs: dict, message: str) -> None:
    store, embedder = FakeSearchStore(_results(1)), FakeEmbedder()

    with pytest.raises(SearchValidationError, match=message):
        SearchService(store, embedder).search(**kwargs)

    assert store.count_calls == store.search_calls == []
    assert embedder.query_calls == []


def test_embedder_with_other_model_or_dimensions_is_rejected() -> None:
    class OtherModel(FakeEmbedder):
        model = "text-embedding-004"

    class OtherSize(FakeEmbedder):
        dimensions = 3072

    for embedder in (OtherModel(), OtherSize()):
        with pytest.raises(ConfigurationError, match="gemini-embedding-001 with 768"):
            SearchService(FakeSearchStore(), embedder)


@pytest.mark.parametrize(
    "vector",
    [[0.1] * (EMBEDDING_DIMENSIONS - 1), [math.nan] + [0.1] * (EMBEDDING_DIMENSIONS - 1)],
)
def test_invalid_query_vector_is_rejected_before_searching(vector: list[float]) -> None:
    store = FakeSearchStore(_results(2))

    with pytest.raises(EmbeddingError, match="nothing was searched"):
        SearchService(store, FakeEmbedder(query_vector=vector)).search("vpn")

    assert store.search_calls == []


def test_embedding_failure_propagates_and_nothing_is_searched() -> None:
    store = FakeSearchStore(_results(2))
    embedder = FakeEmbedder(error=EmbeddingError("Gemini API error (503)"))

    with pytest.raises(EmbeddingError, match="503"):
        SearchService(store, embedder).search("vpn")

    assert store.search_calls == []


def test_store_failure_propagates() -> None:
    store = FakeSearchStore(error=DatabaseOperationError("Could not count indexed chunks"))
    with pytest.raises(DatabaseOperationError):
        SearchService(store, FakeEmbedder()).search("vpn")


def test_elapsed_time_uses_injected_clock() -> None:
    ticks = iter([10.0, 10.25])
    response = SearchService(
        FakeSearchStore(_results(1)), FakeEmbedder(), clock=lambda: next(ticks)
    ).search("vpn")
    assert response.elapsed_seconds == pytest.approx(0.25)


def test_query_and_documents_use_same_model_and_dimensions_with_gemini_adapter() -> None:
    """Through the real GeminiEmbedder (fake SDK client): query vs. document task types."""
    embedder, models = make_embedder()
    embedder.embed_documents(["Reset your password from the login page."])

    SearchService(FakeSearchStore(_results(1)), embedder).search("forgot password")

    document_call, query_call = models.embed_calls
    assert query_call["contents"] == ["forgot password"]
    assert query_call["config"].task_type == QUERY_TASK_TYPE == "RETRIEVAL_QUERY"
    assert document_call["config"].task_type == DOCUMENT_TASK_TYPE == "RETRIEVAL_DOCUMENT"
    assert query_call["model"] == document_call["model"] == EMBEDDING_MODEL
    assert (
        query_call["config"].output_dimensionality
        == document_call["config"].output_dimensionality
        == EMBEDDING_DIMENSIONS
    )

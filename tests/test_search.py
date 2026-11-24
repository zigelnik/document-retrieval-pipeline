"""Tests for semantic search: validation, the search service, and the pgvector query.

Unit tests use a fake embedder and store: no network and no database. Tests
marked ``integration`` run the real SQL against the Docker Compose database,
on private temporary copies of the tables (``isolated_db_conn``), so results
never include, and never change, documents already in the database.
"""

from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from src.config import DEFAULT_TOP_K, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, MAX_TOP_K
from src.database import PostgresDocumentRepository
from src.embeddings import DOCUMENT_TASK_TYPE, QUERY_TASK_TYPE
from src.exceptions import (
    ConfigurationError,
    DatabaseOperationError,
    EmbeddingError,
    SearchValidationError,
)
from src.indexing_service import ChunkSettings, IndexingService
from src.models import NewChunk, NewDocument, SearchScope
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


# --- Integration: real pgvector SQL on isolated tables ----------------------------


def _direction(*weights: float) -> list[float]:
    """A 768-dimensional vector whose first components are ``weights``."""
    return [*weights, *([0.0] * (EMBEDDING_DIMENSIONS - len(weights)))]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


QUERY = _direction(1.0, 0.0)


def _store_document(
    repo: PostgresDocumentRepository,
    tmp_path: Path,
    name: str,
    vectors: list[list[float]],
    *,
    model: str = EMBEDDING_MODEL,
    strategy: str = "paragraph",
) -> NewDocument:
    document = NewDocument(
        id=uuid4(),
        filename=name,
        source_path=str(tmp_path.resolve() / name),
        file_hash=uuid4().hex * 2,
        content_hash=uuid4().hex * 2,
        file_size_bytes=100,
        split_strategy=strategy,
        chunk_size=500,
        overlap=0,
        embedding_model=model,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
    )
    chunks = [
        NewChunk(
            chunk_index=i,
            text=f"{name} chunk {i}",
            embedding=vector,
            page_number=i + 1 if name.endswith(".pdf") else None,
        )
        for i, vector in enumerate(vectors)
    ]
    repo.insert_document(document, chunks)
    return document


@pytest.fixture
def corpus(isolated_db_conn: psycopg.Connection, tmp_path: Path):
    """Three documents whose chunk vectors have known cosine similarity to QUERY."""
    repo = PostgresDocumentRepository(isolated_db_conn)
    documents = {
        "a.docx": _store_document(
            repo, tmp_path, "a.docx", [_direction(1, 0), _direction(0, 1)]  # 1.0, 0.0
        ),
        "b.pdf": _store_document(
            repo, tmp_path, "b.pdf", [_direction(1, 1), _direction(-1, 0)],  # 0.707, -1.0
            strategy="sentence",
        ),
        "c.docx": _store_document(
            repo, tmp_path, "c.docx", [_direction(1, 2), _direction(1, 3), _direction(1, 4)],
        ),  # 0.447, 0.316, 0.243
    }
    return repo, documents


@pytest.mark.integration
def test_integration_empty_database_returns_no_results_without_embedding(
    isolated_db_conn: psycopg.Connection,
) -> None:
    embedder = FakeEmbedder()
    service = SearchService(PostgresDocumentRepository(isolated_db_conn), embedder)

    response = service.search("anything at all")

    assert response.results == ()
    assert response.scope == SearchScope(0, 0)
    assert embedder.query_calls == []


@pytest.mark.integration
def test_integration_results_ranked_by_cosine_similarity_across_documents(corpus) -> None:
    repo, documents = corpus
    service = SearchService(repo, FakeEmbedder(query_vector=QUERY))

    response = service.search("query", top_k=10)

    ranked = [(r.filename, r.chunk_index) for r in response.results]
    assert ranked == [
        ("a.docx", 0), ("b.pdf", 0), ("c.docx", 0), ("c.docx", 1),
        ("c.docx", 2), ("a.docx", 1), ("b.pdf", 1),
    ]
    assert response.scope == SearchScope(chunk_count=7, document_count=3)
    # Similarity is 1 - cosine distance, matching an independent computation.
    expected_vectors = [
        _direction(1, 0), _direction(1, 1), _direction(1, 2), _direction(1, 3),
        _direction(1, 4), _direction(0, 1), _direction(-1, 0),
    ]
    for result, vector in zip(response.results, expected_vectors):
        assert result.cosine_similarity == pytest.approx(_cosine(QUERY, vector), abs=1e-6)
    similarities = [r.cosine_similarity for r in response.results]
    assert similarities == sorted(similarities, reverse=True)
    assert similarities[0] == pytest.approx(1.0) and similarities[-1] == pytest.approx(-1.0)


@pytest.mark.integration
def test_integration_result_carries_identifiers_and_metadata(corpus, tmp_path: Path) -> None:
    repo, documents = corpus
    service = SearchService(repo, FakeEmbedder(query_vector=_direction(1, 1)))

    top = service.search("query", top_k=1).results[0]

    b = documents["b.pdf"]
    assert top.document_id == b.id
    assert (top.filename, top.source_path) == ("b.pdf", str(tmp_path.resolve() / "b.pdf"))
    assert (top.chunk_index, top.split_strategy, top.page_number) == (0, "sentence", 1)
    assert top.chunk_text == "b.pdf chunk 0"
    assert isinstance(top.chunk_id, int)
    assert top.cosine_similarity == pytest.approx(1.0)


@pytest.mark.integration
def test_integration_default_top_k_is_five(corpus) -> None:
    repo, _ = corpus
    response = SearchService(repo, FakeEmbedder(query_vector=QUERY)).search("query")
    assert len(response.results) == DEFAULT_TOP_K == 5
    assert response.scope.chunk_count == 7


@pytest.mark.integration
def test_integration_top_k_limits_results(corpus) -> None:
    repo, _ = corpus
    response = SearchService(repo, FakeEmbedder(query_vector=QUERY)).search("query", top_k=2)
    assert [(r.filename, r.chunk_index) for r in response.results] == [("a.docx", 0), ("b.pdf", 0)]


@pytest.mark.integration
def test_integration_filename_filter_is_case_insensitive_exact_match(corpus) -> None:
    repo, documents = corpus
    service = SearchService(repo, FakeEmbedder(query_vector=QUERY))

    response = service.search("query", top_k=10, filename="C.DOCX")

    assert {r.document_id for r in response.results} == {documents["c.docx"].id}
    assert [r.chunk_index for r in response.results] == [0, 1, 2]
    assert response.scope == SearchScope(chunk_count=3, document_count=1)
    # A partial name is not a match.
    assert service.search("query", filename="c").results == ()


@pytest.mark.integration
def test_integration_unknown_filename_returns_nothing_without_embedding(corpus) -> None:
    repo, _ = corpus
    embedder = FakeEmbedder(query_vector=QUERY)

    response = SearchService(repo, embedder).search("query", filename="missing.docx")

    assert response.results == ()
    assert response.scope == SearchScope(0, 0)
    assert embedder.query_calls == []


@pytest.mark.integration
def test_integration_filename_is_bound_as_a_parameter(corpus) -> None:
    repo, _ = corpus
    service = SearchService(repo, FakeEmbedder(query_vector=QUERY))

    for hostile in ("x' OR '1'='1", "a.docx'; DROP TABLE documents; --", "%", "a.docx%"):
        assert service.search("query", filename=hostile).results == ()

    assert len(service.search("query", top_k=10).results) == 7  # table intact


@pytest.mark.integration
def test_integration_chunks_from_another_embedding_model_are_not_compared(
    corpus, tmp_path: Path
) -> None:
    repo, _ = corpus
    _store_document(repo, tmp_path, "legacy.docx", [QUERY], model="text-embedding-004")

    response = SearchService(repo, FakeEmbedder(query_vector=QUERY)).search("query", top_k=10)

    assert "legacy.docx" not in {r.filename for r in response.results}
    assert response.scope == SearchScope(chunk_count=7, document_count=3)


@pytest.mark.integration
def test_integration_indexed_document_is_found_by_search(
    isolated_db_conn: psycopg.Connection, make_docx
) -> None:
    """End to end with fakes: index a DOCX with the indexing service, then search it."""
    repo = PostgresDocumentRepository(isolated_db_conn)
    path = make_docx(
        "guide.docx",
        [
            "Password reset. Use the Forgot password link on the login page.",
            "VPN troubleshooting. Restart the VPN client and check your network.",
        ],
    )
    indexed = IndexingService(repo, FakeEmbedder()).index_file(
        path, ChunkSettings("paragraph", 80, 0)
    )
    first_chunk = "Password reset. Use the Forgot password link on the login page."
    second_chunk = "VPN troubleshooting. Restart the VPN client and check your network."
    assert indexed.chunk_count == 2
    assert fake_vector(first_chunk) != fake_vector(second_chunk)  # ranking is decidable

    response = SearchService(
        repo, FakeEmbedder(query_vector=fake_vector(second_chunk))
    ).search("vpn", top_k=10)

    assert response.scope == SearchScope(chunk_count=indexed.chunk_count, document_count=1)
    top = response.results[0]
    assert (top.document_id, top.chunk_text) == (indexed.document_id, second_chunk)
    assert top.cosine_similarity == pytest.approx(1.0)

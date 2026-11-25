"""Unit tests for the Gemini embedding adapter.

No test here makes a network request or needs a Gemini API key:

- Most tests inject a fake client with ``models.embed_content`` and
  ``models.count_tokens``.
- The SDK transport tests run the real ``google-genai`` client against an
  in-memory HTTP transport, to check the request payload the SDK sends and
  its bounded retry behavior.
"""

from __future__ import annotations

import json
import math
import zlib
from types import SimpleNamespace
from typing import Any

import pytest
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.embeddings import (
    DOCUMENT_TASK_TYPE,
    MAX_BATCH_SIZE,
    QUERY_TASK_TYPE,
    RATE_LIMIT_DEFAULT_WAIT_SECONDS,
    RATE_LIMIT_MAX_RETRIES,
    RATE_LIMIT_MAX_WAIT_SECONDS,
    RATE_LIMIT_WAIT_MARGIN_SECONDS,
    RETRY_ATTEMPTS,
    TOKEN_OVERHEAD_MARGIN,
    GeminiEmbedder,
    RateLimit,
    create_gemini_client,
    default_http_options,
    rate_limit_info,
    token_upper_bound,
)
from src.exceptions import (
    ConfigurationError,
    EmbeddingError,
    EmbeddingInputTooLongError,
    EmbeddingQuotaExceededError,
)

DIMS = 768
FAKE_API_KEY = "fake-key-s3cret"


def text_id(text: str) -> float:
    """A deterministic per-text value, stored in the fake vector's first slot."""
    return float(zlib.crc32(text.encode("utf-8")) % 1000 + 1)


def fake_vector(text: str, dims: int = DIMS) -> list[float]:
    return [text_id(text)] + [0.01] * (dims - 1)


class FakeModels:
    """Records calls and returns valid embeddings unless told otherwise."""

    def __init__(
        self,
        *,
        token_count: int | None = None,
        embed_errors: list[BaseException | None] | None = None,
        count_error: BaseException | None = None,
        response_factory: Any = None,
    ) -> None:
        self.embed_calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []
        self._token_count = token_count
        self._embed_errors = list(embed_errors or [])
        self._count_error = count_error
        self._response_factory = response_factory

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.embed_calls.append({"model": model, "contents": list(contents), "config": config})
        if self._embed_errors:
            error = self._embed_errors.pop(0)
            if error is not None:
                raise error
        if self._response_factory is not None:
            return self._response_factory(contents)
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=fake_vector(t)) for t in contents]
        )

    def count_tokens(self, *, model: str, contents: str) -> Any:
        self.count_calls.append({"model": model, "contents": contents})
        if self._count_error is not None:
            raise self._count_error
        return types.CountTokensResponse(total_tokens=self._token_count)


def make_embedder(models: FakeModels | None = None, **kwargs: Any) -> tuple[GeminiEmbedder, FakeModels]:
    models = models or FakeModels()
    return GeminiEmbedder(SimpleNamespace(models=models), **kwargs), models


def api_error(code: int, status: str, reason: str | None = None) -> genai_errors.APIError:
    error: dict[str, Any] = {"code": code, "status": status, "message": "synthetic error"}
    if reason:
        error["details"] = [
            {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}
        ]
    cls = genai_errors.ServerError if code >= 500 else genai_errors.ClientError
    return cls(code, {"error": error})


# --- Model, dimensions, and task types --------------------------------------


def test_embed_documents_uses_document_task_type_model_and_dimensions() -> None:
    embedder, models = make_embedder()

    vectors = embedder.embed_documents(["VPN setup guide.", "Password reset steps."])

    assert len(vectors) == 2
    assert all(len(v) == DIMS for v in vectors)
    (call,) = models.embed_calls
    assert call["model"] == "gemini-embedding-001"
    assert call["config"].task_type == DOCUMENT_TASK_TYPE == "RETRIEVAL_DOCUMENT"
    assert call["config"].output_dimensionality == DIMS


def test_embed_query_uses_query_task_type_model_and_dimensions() -> None:
    embedder, models = make_embedder()

    vector = embedder.embed_query("How do I reset a password?")

    assert len(vector) == DIMS
    assert all(isinstance(value, float) for value in vector)
    (call,) = models.embed_calls
    assert call["contents"] == ["How do I reset a password?"]
    assert call["model"] == "gemini-embedding-001"
    assert call["config"].task_type == QUERY_TASK_TYPE == "RETRIEVAL_QUERY"
    assert call["config"].output_dimensionality == DIMS


def test_documents_and_queries_share_model_and_dimensions() -> None:
    embedder, models = make_embedder()

    embedder.embed_documents(["chunk text"])
    embedder.embed_query("query text")

    doc_call, query_call = models.embed_calls
    assert doc_call["model"] == query_call["model"] == embedder.model
    assert (
        doc_call["config"].output_dimensionality
        == query_call["config"].output_dimensionality
        == embedder.dimensions
        == 768
    )
    assert doc_call["config"].task_type != query_call["config"].task_type


# --- Batching and ordering --------------------------------------------------


def test_batches_at_api_maximum_and_preserves_order() -> None:
    texts = [f"synthetic chunk number {i}" for i in range(250)]
    embedder, models = make_embedder()

    vectors = embedder.embed_documents(texts)

    assert [len(call["contents"]) for call in models.embed_calls] == [100, 100, 50]
    sent = [text for call in models.embed_calls for text in call["contents"]]
    assert sent == texts
    assert [v[0] for v in vectors] == [text_id(t) for t in texts]


def test_custom_batch_size() -> None:
    embedder, models = make_embedder(batch_size=7)

    embedder.embed_documents([f"chunk {i}" for i in range(15)])

    assert [len(call["contents"]) for call in models.embed_calls] == [7, 7, 1]


@pytest.mark.parametrize("batch_size", [0, -1, MAX_BATCH_SIZE + 1, True, 2.5])
def test_invalid_batch_size_rejected(batch_size: Any) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        GeminiEmbedder(SimpleNamespace(models=FakeModels()), batch_size=batch_size)


def test_empty_document_list_makes_no_request() -> None:
    embedder, models = make_embedder()

    assert embedder.embed_documents([]) == []
    assert models.embed_calls == []


def test_single_string_is_not_treated_as_a_sequence_of_characters() -> None:
    embedder, models = make_embedder()

    with pytest.raises(TypeError, match="sequence of strings"):
        embedder.embed_documents("one chunk")  # type: ignore[arg-type]
    assert models.embed_calls == []


def test_input_text_is_sent_unchanged() -> None:
    text = "  Line one.\n\nLine two with ünïcödé and trailing space. "
    embedder, models = make_embedder()

    embedder.embed_documents([text])

    assert models.embed_calls[0]["contents"] == [text]


# --- Input validation -------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "\n\t "])
def test_empty_document_text_rejected_before_any_request(bad: str) -> None:
    embedder, models = make_embedder()

    with pytest.raises(EmbeddingError, match="Chunk at index 1 is empty"):
        embedder.embed_documents(["valid chunk", bad])
    assert models.embed_calls == []


def test_non_string_document_rejected() -> None:
    embedder, models = make_embedder()

    with pytest.raises(EmbeddingError, match="must be text"):
        embedder.embed_documents(["valid", None])  # type: ignore[list-item]
    assert models.embed_calls == []


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_query_rejected(bad: str) -> None:
    embedder, models = make_embedder()

    with pytest.raises(EmbeddingError, match="Search query is empty"):
        embedder.embed_query(bad)
    assert models.embed_calls == []


# --- Token limit (never truncate) -------------------------------------------


def test_short_text_skips_count_tokens_request() -> None:
    # 1,000 ASCII characters can never exceed 2,048 tokens.
    embedder, models = make_embedder()

    embedder.embed_documents(["a " * 500])

    assert models.count_calls == []
    assert len(models.embed_calls) == 1


def test_long_text_within_limit_is_counted_and_embedded() -> None:
    long_text = "word " * 1000  # 5,000 bytes: above the local bound, so it is counted.
    embedder, models = make_embedder(FakeModels(token_count=1001))

    vectors = embedder.embed_documents([long_text])

    assert len(vectors) == 1
    assert models.count_calls == [{"model": "gemini-embedding-001", "contents": long_text}]
    assert models.embed_calls[0]["contents"] == [long_text]


def test_text_at_exact_limit_is_accepted() -> None:
    embedder, _ = make_embedder(FakeModels(token_count=2048))

    assert len(embedder.embed_documents(["word " * 1000])) == 1


def test_over_limit_document_rejected_without_any_embedding_request() -> None:
    secret_text = "confidential-content " * 300
    embedder, models = make_embedder(FakeModels(token_count=2049))

    with pytest.raises(EmbeddingInputTooLongError) as exc_info:
        embedder.embed_documents(["short valid chunk", secret_text])

    message = str(exc_info.value)
    assert "Chunk at index 1" in message
    assert "2,049 tokens" in message
    assert "2,048" in message
    assert "never truncated" in message
    assert "confidential-content" not in message
    assert models.embed_calls == []  # Nothing was sent for embedding, not even chunk 0.


def test_over_limit_query_rejected() -> None:
    embedder, models = make_embedder(FakeModels(token_count=5000))

    with pytest.raises(EmbeddingInputTooLongError, match="Search query has 5,000 tokens"):
        embedder.embed_query("long query " * 400)
    assert models.embed_calls == []


def test_over_limit_error_is_an_embedding_error() -> None:
    assert issubclass(EmbeddingInputTooLongError, EmbeddingError)


def test_count_tokens_failure_raises_embedding_error() -> None:
    models = FakeModels(count_error=api_error(503, "UNAVAILABLE"))
    embedder, _ = make_embedder(models)

    with pytest.raises(EmbeddingError, match="Could not count tokens"):
        embedder.embed_documents(["word " * 1000])
    assert models.embed_calls == []


def test_missing_token_count_raises_embedding_error() -> None:
    embedder, models = make_embedder(FakeModels(token_count=None))

    with pytest.raises(EmbeddingError, match="no token count"):
        embedder.embed_documents(["word " * 1000])
    assert models.embed_calls == []


def test_token_upper_bound_counts_utf8_bytes_plus_margin() -> None:
    assert token_upper_bound("hello") == 5 + TOKEN_OVERHEAD_MARGIN
    assert token_upper_bound("日本") == 6 + TOKEN_OVERHEAD_MARGIN  # 3 bytes each
    assert token_upper_bound("🙂") == 4 + TOKEN_OVERHEAD_MARGIN


def test_token_upper_bound_accounts_for_nfkc_expansion() -> None:
    # U+FDFA is 3 UTF-8 bytes but expands to 18 characters under NFKC.
    ligature = "ﷺ"
    assert token_upper_bound(ligature) > 3 + TOKEN_OVERHEAD_MARGIN


@pytest.mark.parametrize(
    ("text", "observed_tokens"),
    # Token counts observed from the live countTokens API (including its
    # one-token request overhead) during Milestone 2 development.
    [
        ("hello world", 3),
        ("The VPN client fails to connect after a password reset.", 12),
        ("日本語のテキストです。" * 3, 16),
        ("🙂" * 10, 11),
    ],
)
def test_token_upper_bound_is_not_below_observed_counts(text: str, observed_tokens: int) -> None:
    assert token_upper_bound(text) >= observed_tokens


# --- Response validation ----------------------------------------------------


def _response_with(values_by_text: Any) -> Any:
    def factory(contents: list[str]) -> Any:
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=values_by_text(t)) for t in contents]
        )

    return factory


def test_wrong_embedding_count_raises() -> None:
    models = FakeModels(
        response_factory=lambda contents: types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=fake_vector("x"))]
        )
    )
    embedder, _ = make_embedder(models)

    with pytest.raises(EmbeddingError, match="returned 1 embeddings for 2 inputs"):
        embedder.embed_documents(["a", "b"])


@pytest.mark.parametrize("response", [types.EmbedContentResponse(), SimpleNamespace()])
def test_missing_embeddings_raise(response: Any) -> None:
    embedder, _ = make_embedder(FakeModels(response_factory=lambda contents: response))

    with pytest.raises(EmbeddingError, match="returned 0 embeddings for 1 inputs"):
        embedder.embed_query("query")


@pytest.mark.parametrize("values", [None, []])
def test_missing_embedding_values_raise(values: Any) -> None:
    embedder, _ = make_embedder(FakeModels(response_factory=_response_with(lambda t: values)))

    with pytest.raises(EmbeddingError, match="no embedding values for input 0"):
        embedder.embed_documents(["a"])


@pytest.mark.parametrize("dims", [1, 767, 769, 1536, 3072])
def test_wrong_dimensions_raise(dims: int) -> None:
    embedder, _ = make_embedder(
        FakeModels(response_factory=_response_with(lambda t: fake_vector(t, dims)))
    )

    with pytest.raises(EmbeddingError, match=f"{dims}-dimensional embedding .* expected 768"):
        embedder.embed_documents(["a"])


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, "0.5", None, True])
def test_non_finite_or_non_numeric_values_raise(bad_value: Any) -> None:
    def values(text: str) -> list[Any]:
        vector: list[Any] = fake_vector(text)
        vector[100] = bad_value
        return vector

    embedder, _ = make_embedder(FakeModels(response_factory=_response_with(values)))

    with pytest.raises(EmbeddingError, match="non-numeric or non-finite values for input 0"):
        embedder.embed_documents(["a"])


def test_zero_vector_raises() -> None:
    embedder, _ = make_embedder(FakeModels(response_factory=_response_with(lambda t: [0.0] * DIMS)))

    with pytest.raises(EmbeddingError, match="all-zero embedding"):
        embedder.embed_query("query")


def test_invalid_vector_error_reports_global_input_position() -> None:
    def values(text: str) -> list[float]:
        return fake_vector(text, 10) if text == "chunk 5" else fake_vector(text)

    embedder, _ = make_embedder(
        FakeModels(response_factory=_response_with(values)), batch_size=4
    )

    with pytest.raises(EmbeddingError, match="for input 5;"):
        embedder.embed_documents([f"chunk {i}" for i in range(8)])


def test_integer_values_are_returned_as_floats() -> None:
    embedder, _ = make_embedder(FakeModels(response_factory=_response_with(lambda t: [1] * DIMS)))

    vector = embedder.embed_query("query")

    assert all(type(value) is float for value in vector)


# --- API error handling -----------------------------------------------------


def test_invalid_api_key_error_is_controlled_and_safe() -> None:
    models = FakeModels(embed_errors=[api_error(400, "INVALID_ARGUMENT", "API_KEY_INVALID")])
    embedder, _ = make_embedder(models)

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["secret chunk text"])

    message = str(exc_info.value)
    assert "400 INVALID_ARGUMENT, API_KEY_INVALID" in message
    assert "GEMINI_API_KEY" in message
    assert FAKE_API_KEY not in message
    assert "secret chunk text" not in message
    assert isinstance(exc_info.value.__cause__, genai_errors.APIError)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (api_error(403, "PERMISSION_DENIED"), "authentication failed"),
        (api_error(503, "UNAVAILABLE"), "service is unavailable"),
        (api_error(500, "INTERNAL"), "service is unavailable"),
        (api_error(400, "INVALID_ARGUMENT"), "request was rejected"),
    ],
)
def test_api_errors_map_to_embedding_error(error: genai_errors.APIError, expected: str) -> None:
    embedder, _ = make_embedder(FakeModels(embed_errors=[error]))

    with pytest.raises(EmbeddingError, match=expected) as exc_info:
        embedder.embed_query("query")
    assert f"{error.code} {error.status}" in str(exc_info.value)


@pytest.mark.parametrize("error", [ConnectionError("network down"), TimeoutError(), OSError()])
def test_transport_errors_map_to_embedding_error(error: BaseException) -> None:
    embedder, _ = make_embedder(FakeModels(embed_errors=[error]))

    with pytest.raises(EmbeddingError, match=type(error).__name__) as exc_info:
        embedder.embed_query("query")
    assert exc_info.value.__cause__ is error


def test_failure_in_later_batch_returns_no_partial_result() -> None:
    models = FakeModels(embed_errors=[None, api_error(503, "UNAVAILABLE")])
    embedder, _ = make_embedder(models, batch_size=2)

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["a", "b", "c", "d"])
    assert len(models.embed_calls) == 2


# --- Rate limits (HTTP 429) ---------------------------------------------------

MINUTE_QUOTA_ID = "EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier"
DAY_QUOTA_ID = "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"


def quota_details(*violations: tuple[str, str], retry_delay: str | None = None) -> list[dict]:
    """``google.rpc`` details shaped like a real Gemini 429 response."""
    details: list[dict[str, Any]] = [
        {"@type": "type.googleapis.com/google.rpc.Help", "links": [{"url": "https://ai.google.dev"}]},
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [
                {
                    "quotaMetric": "generativelanguage.googleapis.com/embed_content_free_tier_requests",
                    "quotaId": quota_id,
                    "quotaDimensions": {"location": "global", "model": "gemini-embedding-1.0"},
                    "quotaValue": value,
                }
                for quota_id, value in violations
            ],
        },
    ]
    if retry_delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    return details


def quota_error(*violations: tuple[str, str], retry_delay: str | None = None) -> genai_errors.APIError:
    error = {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "message": "You exceeded your current quota.",
        "details": quota_details(*violations, retry_delay=retry_delay),
    }
    return genai_errors.ClientError(429, {"error": error})


def per_minute_error(retry_delay: str | None = "17s") -> genai_errors.APIError:
    return quota_error((MINUTE_QUOTA_ID, "100"), retry_delay=retry_delay)


def daily_error() -> genai_errors.APIError:
    return quota_error((DAY_QUOTA_ID, "1000"), retry_delay="70232s")


def recording_embedder(models: FakeModels, **kwargs: Any) -> tuple[GeminiEmbedder, list[float], list[str]]:
    """An embedder whose waits and notifications are recorded instead of performed."""
    sleeps: list[float] = []
    notes: list[str] = []
    embedder, _ = make_embedder(models, sleep=sleeps.append, notify=notes.append, **kwargs)
    return embedder, sleeps, notes


def test_rate_limit_info_reads_period_limit_and_retry_delay() -> None:
    assert rate_limit_info(per_minute_error("17.5s")) == RateLimit("minute", 100, 17.5)
    assert rate_limit_info(daily_error()) == RateLimit("day", 1000, 70232.0)
    assert rate_limit_info(api_error(429, "RESOURCE_EXHAUSTED")) == RateLimit(None, None, None)
    assert rate_limit_info(api_error(503, "UNAVAILABLE")) is None


def test_daily_violation_wins_over_per_minute_violation() -> None:
    error = quota_error((MINUTE_QUOTA_ID, "100"), (DAY_QUOTA_ID, "1000"), retry_delay="5s")
    assert rate_limit_info(error) == RateLimit("day", 1000, 5.0)


def test_daily_quota_fails_fast_without_waiting() -> None:
    models = FakeModels(embed_errors=[daily_error()])
    embedder, sleeps, notes = recording_embedder(models)

    with pytest.raises(EmbeddingQuotaExceededError) as exc_info:
        embedder.embed_documents(["secret chunk text"])

    message = str(exc_info.value)
    assert sleeps == [] and notes == []
    assert len(models.embed_calls) == 1
    assert "429 RESOURCE_EXHAUSTED" in message
    assert "daily quota (1,000 requests per day) is used up" in message
    assert "Retrying now cannot succeed" in message
    assert "about 19 h 31 min (around " in message
    assert "secret chunk text" not in message and FAKE_API_KEY not in message
    assert exc_info.value.retry_after_seconds == 70232.0
    assert isinstance(exc_info.value, EmbeddingError)  # callers catching EmbeddingError still work


def test_daily_quota_on_search_query_fails_fast() -> None:
    embedder, sleeps, _ = recording_embedder(FakeModels(embed_errors=[daily_error()]))

    with pytest.raises(EmbeddingQuotaExceededError, match="daily quota"):
        embedder.embed_query("how to read from file?")
    assert sleeps == []


def test_per_minute_limit_waits_suggested_delay_then_resends_same_batch() -> None:
    models = FakeModels(embed_errors=[per_minute_error("17s"), None])
    embedder, sleeps, notes = recording_embedder(models)

    vectors = embedder.embed_documents(["first", "second"])

    assert [v[0] for v in vectors] == [text_id("first"), text_id("second")]
    assert sleeps == [17.0 + RATE_LIMIT_WAIT_MARGIN_SECONDS]
    assert [call["contents"] for call in models.embed_calls] == [["first", "second"]] * 2
    assert notes == [
        "Gemini per-minute rate limit (100 requests per minute) reached; "
        f"waiting 18 s before retrying (wait 1 of {RATE_LIMIT_MAX_RETRIES})"
    ]


def test_rate_limit_waits_happen_per_batch_and_keep_order() -> None:
    models = FakeModels(embed_errors=[None, per_minute_error("3s"), None])
    embedder, sleeps, _ = recording_embedder(models, batch_size=2)

    vectors = embedder.embed_documents(["a", "b", "c", "d"])

    assert [v[0] for v in vectors] == [text_id(t) for t in "abcd"]
    assert [call["contents"] for call in models.embed_calls] == [["a", "b"], ["c", "d"], ["c", "d"]]
    assert sleeps == [4.0]


def test_per_minute_waits_are_bounded() -> None:
    models = FakeModels(embed_errors=[per_minute_error("10s")] * (RATE_LIMIT_MAX_RETRIES + 1))
    embedder, sleeps, notes = recording_embedder(models)

    with pytest.raises(EmbeddingQuotaExceededError) as exc_info:
        embedder.embed_query("query")

    assert len(sleeps) == len(notes) == RATE_LIMIT_MAX_RETRIES
    assert len(models.embed_calls) == RATE_LIMIT_MAX_RETRIES + 1
    assert f"still exceeded after waiting {RATE_LIMIT_MAX_RETRIES} times" in str(exc_info.value)


def test_long_suggested_wait_is_not_waited_out() -> None:
    error = quota_error(retry_delay=f"{RATE_LIMIT_MAX_WAIT_SECONDS + 480:.0f}s")  # 10 min
    embedder, sleeps, _ = recording_embedder(FakeModels(embed_errors=[error]))

    with pytest.raises(EmbeddingQuotaExceededError, match="asks to wait about 10 min"):
        embedder.embed_query("query")
    assert sleeps == []


def test_rate_limit_without_details_uses_default_wait() -> None:
    models = FakeModels(embed_errors=[api_error(429, "RESOURCE_EXHAUSTED"), None])
    embedder, sleeps, notes = recording_embedder(models)

    embedder.embed_query("query")

    assert sleeps == [RATE_LIMIT_DEFAULT_WAIT_SECONDS]
    assert notes[0].startswith("Gemini rate limit reached; waiting 30 s")


def test_rate_limit_on_count_tokens_is_handled_too() -> None:
    models = FakeModels(token_count=10, count_error=daily_error())
    embedder, sleeps, _ = recording_embedder(models)

    with pytest.raises(EmbeddingQuotaExceededError, match="Could not count tokens: .*daily quota"):
        embedder.embed_documents(["x" * 3000])  # long enough to need countTokens
    assert sleeps == [] and models.embed_calls == []


# --- Client construction ----------------------------------------------------


def test_missing_api_key_raises_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # An empty value in the environment takes precedence over any local .env.
    monkeypatch.setenv("GEMINI_API_KEY", "")

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        GeminiEmbedder()


def test_create_gemini_client_uses_developer_api_without_sending_requests() -> None:
    client = create_gemini_client(FAKE_API_KEY)

    assert isinstance(client, genai.Client)
    assert client.vertexai is False


def test_default_http_options_bound_retries_to_transient_errors() -> None:
    options = default_http_options()
    retry = options.retry_options

    assert options.timeout and options.timeout > 0
    assert 1 < retry.attempts <= 5
    assert retry.initial_delay > 0 and retry.max_delay >= retry.initial_delay
    assert retry.exp_base > 1 and retry.jitter > 0
    assert {408, 500, 502, 503, 504} <= set(retry.http_status_codes)
    assert not {400, 401, 403, 404} & set(retry.http_status_codes)
    # 429 is handled by GeminiEmbedder (quota-aware), not by blind SDK backoff.
    assert 429 not in retry.http_status_codes


# --- Real SDK over an in-memory HTTP transport (no network) -----------------


def _http_module() -> Any:
    """The httpx flavor the installed SDK uses (httpx2 for google-genai 3.x)."""
    try:
        import httpx2

        return httpx2
    except ImportError:
        return pytest.importorskip("httpx")


class _RecordingTransport:
    """Serves queued (status, json) responses and records request bodies."""

    def __init__(self, responses: list[tuple[int, dict[str, Any]]]) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: Any) -> Any:
        self.requests.append((request.url.path, json.loads(request.content)))
        status, body = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return _http_module().Response(status, json=body)


def _sdk_embedder(transport: _RecordingTransport, sleeps: list[float] | None = None) -> GeminiEmbedder:
    http = _http_module()
    base = default_http_options().retry_options
    options = types.HttpOptions(
        httpx_client=http.Client(transport=http.MockTransport(transport)),
        retry_options=base.model_copy(update={"initial_delay": 0.0, "max_delay": 0.0, "jitter": 0.0}),
    )
    sleep = sleeps.append if sleeps is not None else (lambda seconds: None)
    return GeminiEmbedder(create_gemini_client(FAKE_API_KEY, http_options=options), sleep=sleep)


def _ok_body(count: int) -> dict[str, Any]:
    return {"embeddings": [{"values": [0.1 * (i + 1)] * DIMS} for i in range(count)]}


def _error_body(code: int, status: str) -> dict[str, Any]:
    return {"error": {"code": code, "status": status, "message": "synthetic"}}


def test_sdk_request_payload_for_documents() -> None:
    transport = _RecordingTransport([(200, _ok_body(2))])

    vectors = _sdk_embedder(transport).embed_documents(["first chunk", "second chunk"])

    assert [v[0] for v in vectors] == pytest.approx([0.1, 0.2])
    ((path, body),) = transport.requests
    assert path.endswith("models/gemini-embedding-001:batchEmbedContents")
    requests = body["requests"]
    assert [r["content"]["parts"][0]["text"] for r in requests] == ["first chunk", "second chunk"]
    assert {r["taskType"] for r in requests} == {"RETRIEVAL_DOCUMENT"}
    assert {r["outputDimensionality"] for r in requests} == {768}
    assert {r["model"] for r in requests} == {"models/gemini-embedding-001"}


def test_sdk_request_payload_for_query() -> None:
    transport = _RecordingTransport([(200, _ok_body(1))])

    _sdk_embedder(transport).embed_query("reset password")

    ((_, body),) = transport.requests
    (request,) = body["requests"]
    assert request["taskType"] == "RETRIEVAL_QUERY"
    assert request["outputDimensionality"] == 768
    assert request["model"] == "models/gemini-embedding-001"


def _quota_body(*violations: tuple[str, str], retry_delay: str) -> dict[str, Any]:
    body = _error_body(429, "RESOURCE_EXHAUSTED")
    body["error"]["details"] = quota_details(*violations, retry_delay=retry_delay)
    return body


def test_sdk_per_minute_rate_limit_waits_suggested_delay_then_succeeds() -> None:
    transport = _RecordingTransport(
        [(429, _quota_body((MINUTE_QUOTA_ID, "100"), retry_delay="17s")), (200, _ok_body(1))]
    )
    sleeps: list[float] = []

    vector = _sdk_embedder(transport, sleeps).embed_query("query")

    assert len(vector) == DIMS
    assert len(transport.requests) == 2
    assert sleeps == [17.0 + RATE_LIMIT_WAIT_MARGIN_SECONDS]  # the API's delay, not SDK backoff


def test_sdk_daily_quota_is_not_retried() -> None:
    transport = _RecordingTransport(
        [(429, _quota_body((DAY_QUOTA_ID, "1000"), retry_delay="70232s"))]
    )
    sleeps: list[float] = []

    with pytest.raises(EmbeddingQuotaExceededError, match="daily quota"):
        _sdk_embedder(transport, sleeps).embed_query("query")
    assert len(transport.requests) == 1  # neither the SDK nor the embedder retried
    assert sleeps == []


def test_sdk_does_not_retry_permanent_errors() -> None:
    transport = _RecordingTransport([(400, _error_body(400, "INVALID_ARGUMENT"))])

    with pytest.raises(EmbeddingError, match="400 INVALID_ARGUMENT"):
        _sdk_embedder(transport).embed_query("query")
    assert len(transport.requests) == 1


def test_sdk_gives_up_after_bounded_retries() -> None:
    transport = _RecordingTransport([(503, _error_body(503, "UNAVAILABLE"))])

    with pytest.raises(EmbeddingError, match="503 UNAVAILABLE"):
        _sdk_embedder(transport).embed_query("query")
    assert len(transport.requests) == RETRY_ATTEMPTS

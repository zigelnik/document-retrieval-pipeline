"""Gemini embedding adapter (``gemini-embedding-001`` via the ``google-genai`` SDK).

Data flow: the text passed to :meth:`GeminiEmbedder.embed_documents` (document
chunks) and :meth:`GeminiEmbedder.embed_query` (search queries) is sent to
Google's Gemini Developer API. Original PDF/DOCX files are never uploaded.

Guarantees:

- Chunks are embedded with ``RETRIEVAL_DOCUMENT`` and queries with
  ``RETRIEVAL_QUERY``, both with the same model and 768 output dimensions.
- Every input is checked against the model's 2,048-token limit before any
  embedding request is sent. Oversized input is rejected, never truncated.
  (The Developer API itself silently truncates over-limit input.)
- Inputs are sent in batches of at most 100 (the API maximum per request);
  returned vectors are in input order.
- Every returned vector is checked for count, dimension, finite values, and
  non-zero length before it is returned.
- Transient failures (HTTP 408/429/5xx, connection errors, timeouts) are
  retried a limited number of times with exponential backoff and jitter by
  the SDK's built-in retry support. Permanent errors (invalid API key,
  invalid input) are not retried.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MAX_INPUT_TOKENS,
    EMBEDDING_MODEL,
    get_gemini_api_key,
)
from src.exceptions import EmbeddingError, EmbeddingInputTooLongError

DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

# batchEmbedContents rejects more than 100 requests in one call.
MAX_BATCH_SIZE = 100
DEFAULT_BATCH_SIZE = MAX_BATCH_SIZE

# HTTP behavior. Retries use the SDK's HttpRetryOptions: delays grow roughly
# 4, 8, 16, 32 seconds (capped at 60) plus up to 1 second of random jitter.
REQUEST_TIMEOUT_MS = 60_000
RETRY_ATTEMPTS = 5  # Including the first attempt.
RETRY_INITIAL_DELAY_SECONDS = 4.0
RETRY_MAX_DELAY_SECONDS = 60.0
RETRY_EXP_BASE = 2.0
RETRY_JITTER_SECONDS = 1.0
RETRYABLE_HTTP_STATUS_CODES: tuple[int, ...] = (408, 429, 500, 502, 503, 504)

# Tokens added to the local upper bound to cover per-request overhead
# (countTokens reports one extra token per request).
TOKEN_OVERHEAD_MARGIN = 8

Embedding = list[float]

_T = TypeVar("_T")
_ERROR_REASON = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_AUTH_REASONS = frozenset({"API_KEY_INVALID", "API_KEY_EXPIRED", "PERMISSION_DENIED"})


def default_http_options() -> types.HttpOptions:
    """Return the HTTP timeout and bounded retry settings for Gemini requests."""
    return types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=RETRY_ATTEMPTS,
            initial_delay=RETRY_INITIAL_DELAY_SECONDS,
            max_delay=RETRY_MAX_DELAY_SECONDS,
            exp_base=RETRY_EXP_BASE,
            jitter=RETRY_JITTER_SECONDS,
            http_status_codes=list(RETRYABLE_HTTP_STATUS_CODES),
        ),
    )


def create_gemini_client(
    api_key: str | None = None, *, http_options: types.HttpOptions | None = None
) -> genai.Client:
    """Create a Gemini Developer API client.

    Creating the client does not send a request.

    Args:
        api_key: The API key. Defaults to ``GEMINI_API_KEY`` from configuration.
        http_options: Overrides :func:`default_http_options` (used by tests).

    Raises:
        ConfigurationError: If no key is given and ``GEMINI_API_KEY`` is not set.
    """
    key = api_key if api_key is not None else get_gemini_api_key()
    return genai.Client(
        api_key=key,
        vertexai=False,
        http_options=http_options if http_options is not None else default_http_options(),
    )


def token_upper_bound(text: str) -> int:
    """Return a locally computed upper bound on the Gemini token count of ``text``.

    The Gemini tokenizer emits at most one token per UTF-8 byte of input
    (unknown characters fall back to one token per byte), so the byte length
    bounds the token count. The NFKC form is also measured, because Unicode
    normalization can expand some characters. :data:`TOKEN_OVERHEAD_MARGIN`
    covers per-request overhead tokens.
    """
    nfkc = unicodedata.normalize("NFKC", text)
    byte_length = max(_utf8_length(text), _utf8_length(nfkc))
    return byte_length + TOKEN_OVERHEAD_MARGIN


class GeminiEmbedder:
    """Generate validated document and query embeddings with Gemini.

    The model, output dimensions, and token limit are fixed class attributes,
    so document and query embeddings are always produced the same way.
    """

    model: str = EMBEDDING_MODEL
    dimensions: int = EMBEDDING_DIMENSIONS
    max_input_tokens: int = EMBEDDING_MAX_INPUT_TOKENS

    def __init__(
        self, client: genai.Client | None = None, *, batch_size: int = DEFAULT_BATCH_SIZE
    ) -> None:
        """Create an embedder.

        Args:
            client: A ``google.genai`` client, or a test double with the same
                ``models.embed_content``/``models.count_tokens`` methods.
                Defaults to :func:`create_gemini_client`.
            batch_size: Maximum texts per embedding request, 1-100.

        Raises:
            ValueError: If ``batch_size`` is out of range.
            ConfigurationError: If no client is given and ``GEMINI_API_KEY`` is not set.
        """
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= MAX_BATCH_SIZE
        ):
            raise ValueError(f"batch_size must be an integer from 1 to {MAX_BATCH_SIZE}.")
        self._client = client if client is not None else create_gemini_client()
        self._batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        """Embed document chunks with ``RETRIEVAL_DOCUMENT``.

        All inputs are validated before the first embedding request, and the
        call is all-or-nothing: it returns one vector per input, in input
        order, or raises.

        Raises:
            EmbeddingInputTooLongError: If any text exceeds the token limit.
            EmbeddingError: If any text is empty, an API call fails, or a
                returned vector is invalid.
        """
        if isinstance(texts, str):
            raise TypeError("embed_documents expects a sequence of strings, not a single string.")
        texts = list(texts)
        for index, text in enumerate(texts):
            self._validate_input(text, f"Chunk at index {index}")

        embeddings: list[Embedding] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            embeddings.extend(self._embed_batch(batch, DOCUMENT_TASK_TYPE, start))
        return embeddings

    def embed_query(self, text: str) -> Embedding:
        """Embed one search query with ``RETRIEVAL_QUERY``.

        Raises:
            EmbeddingInputTooLongError: If the query exceeds the token limit.
            EmbeddingError: If the query is empty, the API call fails, or the
                returned vector is invalid.
        """
        self._validate_input(text, "Search query")
        return self._embed_batch([text], QUERY_TASK_TYPE, 0)[0]

    # --- Internals -----------------------------------------------------------

    def _validate_input(self, text: object, label: str) -> None:
        """Reject non-string, empty, and over-limit input (never truncate)."""
        if not isinstance(text, str):
            raise EmbeddingError(f"{label} must be text (got {type(text).__name__}).")
        if not text.strip():
            raise EmbeddingError(f"{label} is empty; empty text cannot be embedded.")
        if token_upper_bound(text) <= self.max_input_tokens:
            return  # Cannot exceed the limit; no countTokens request needed.
        tokens = self._count_tokens(text)
        if tokens > self.max_input_tokens:
            raise EmbeddingInputTooLongError(
                f"{label} has {tokens:,} tokens, above the {self.max_input_tokens:,}-token "
                f"input limit of {self.model}. Text is never truncated; use a smaller "
                f"chunk size (or a shorter query)."
            )

    def _count_tokens(self, text: str) -> int:
        response = _call_gemini(
            lambda: self._client.models.count_tokens(model=self.model, contents=text),
            "count tokens",
        )
        total = getattr(response, "total_tokens", None)
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise EmbeddingError("Could not count tokens: Gemini returned no token count.")
        return total

    def _embed_batch(self, batch: list[str], task_type: str, offset: int) -> list[Embedding]:
        config = types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=self.dimensions
        )
        response = _call_gemini(
            lambda: self._client.models.embed_content(
                model=self.model, contents=list(batch), config=config
            ),
            "generate embeddings",
        )
        return _validated_vectors(response, len(batch), self.dimensions, offset)


def _validated_vectors(
    response: Any, expected_count: int, dimensions: int, offset: int
) -> list[Embedding]:
    """Return the response's vectors as float lists after validating them.

    Raises:
        EmbeddingError: On a count mismatch, a missing/empty vector, a wrong
            dimension, a non-numeric or non-finite value, or a zero vector
            (which has no direction and breaks cosine similarity).
    """
    embeddings = getattr(response, "embeddings", None) or []
    if len(embeddings) != expected_count:
        raise EmbeddingError(
            f"Gemini returned {len(embeddings)} embeddings for {expected_count} inputs."
        )
    vectors: list[Embedding] = []
    for position, embedding in enumerate(embeddings, start=offset):
        values = getattr(embedding, "values", None)
        if not values:
            raise EmbeddingError(f"Gemini returned no embedding values for input {position}.")
        if len(values) != dimensions:
            raise EmbeddingError(
                f"Gemini returned a {len(values)}-dimensional embedding for input "
                f"{position}; expected {dimensions}."
            )
        if not all(_is_finite_number(value) for value in values):
            raise EmbeddingError(
                f"Gemini returned non-numeric or non-finite values for input {position}."
            )
        vector = [float(value) for value in values]
        if not any(vector):
            raise EmbeddingError(f"Gemini returned an all-zero embedding for input {position}.")
        vectors.append(vector)
    return vectors


def _call_gemini(request: Callable[[], _T], action: str) -> _T:
    """Run one SDK request, converting any failure into :class:`EmbeddingError`.

    The SDK has already applied its bounded retries when an error reaches
    this point. Messages name the HTTP status but never include the API key
    or input text.
    """
    try:
        return request()
    except genai_errors.APIError as exc:
        raise EmbeddingError(_describe_api_error(exc, action)) from exc
    except Exception as exc:  # Network/transport errors and unexpected SDK failures.
        raise EmbeddingError(
            f"Could not {action}: the request to the Gemini API failed "
            f"({type(exc).__name__}). Check your internet connection and try again."
        ) from exc


def _describe_api_error(exc: genai_errors.APIError, action: str) -> str:
    code = exc.code
    reason = _error_reason(exc)
    label = " ".join(str(part) for part in (code, exc.status) if part)
    if reason:
        label += f", {reason}"

    if code in (401, 403) or reason in _AUTH_REASONS:
        hint = "authentication failed. Check that GEMINI_API_KEY is a valid Gemini API key."
    elif code == 429:
        hint = (
            "rate limit or quota exceeded, and retries with backoff did not succeed. "
            "Wait a minute and try again, or check your Gemini API quota."
        )
    elif code in RETRYABLE_HTTP_STATUS_CODES:
        hint = "the Gemini service is unavailable or timed out after retries. Try again later."
    else:
        hint = "the request was rejected."
    return f"Could not {action}: Gemini API error ({label}): {hint}"


def _error_reason(exc: genai_errors.APIError) -> str | None:
    """Return the machine-readable ``reason`` (e.g. ``API_KEY_INVALID``), if any."""
    details = exc.details
    if isinstance(details, dict):
        error = details.get("error", details)
        details = error.get("details") if isinstance(error, dict) else None
    if not isinstance(details, list):
        return None
    for item in details:
        reason = item.get("reason") if isinstance(item, dict) else None
        if isinstance(reason, str) and _ERROR_REASON.fullmatch(reason):
            return reason
    return None


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _utf8_length(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))

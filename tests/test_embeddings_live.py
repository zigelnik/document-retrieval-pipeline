"""Opt-in live tests against the real Gemini API.

Skipped unless ``RUN_LIVE_GEMINI_TESTS=1`` is set and ``GEMINI_API_KEY`` is
configured. These tests send the short synthetic texts below to Google's
Gemini API and use a small amount of API quota.

    RUN_LIVE_GEMINI_TESTS=1 pytest -m live_gemini
"""

from __future__ import annotations

import math
import os

import pytest

from src.config import get_gemini_api_key
from src.embeddings import GeminiEmbedder
from src.exceptions import ConfigurationError, EmbeddingInputTooLongError

pytestmark = pytest.mark.live_gemini

CHUNKS = [
    "To reset your password, open the account portal, choose 'Forgot password', "
    "and follow the link sent to your registered email address.",
    "If the VPN client fails to connect, check that your network allows UDP port "
    "500 and restart the VPN service.",
    "The cafeteria is open from 8 a.m. to 3 p.m. on weekdays.",
]


@pytest.fixture(scope="module")
def embedder() -> GeminiEmbedder:
    if os.environ.get("RUN_LIVE_GEMINI_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_GEMINI_TESTS=1 to run live Gemini API tests.")
    try:
        get_gemini_api_key()
    except ConfigurationError:
        pytest.skip("GEMINI_API_KEY is not configured.")
    return GeminiEmbedder()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_live_document_and_query_embeddings(embedder: GeminiEmbedder) -> None:
    documents = embedder.embed_documents(CHUNKS)
    query = embedder.embed_query("How do I change my forgotten password?")

    assert len(documents) == len(CHUNKS)
    for vector in [*documents, query]:
        assert len(vector) == 768
        assert all(math.isfinite(value) for value in vector)

    similarities = [_cosine(query, document) for document in documents]
    assert similarities.index(max(similarities)) == 0


def test_live_over_limit_input_is_rejected(embedder: GeminiEmbedder) -> None:
    # About 11,000 tokens; the API would silently truncate it, so it must be rejected.
    oversized = " ".join(f"word{i}" for i in range(2500))

    with pytest.raises(EmbeddingInputTooLongError):
        embedder.embed_documents([oversized])

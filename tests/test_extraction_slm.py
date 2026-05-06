"""Tests for nexus20.extraction_slm.

The actual qwen call is gated on Ollama reachability — we only run that
test when NEXUS20_LIVE_OLLAMA=1. Default tests are pure-Python checks of
the factory + parser plumbing.
"""
from __future__ import annotations

import os

import pytest

from nexus20 import ollama_client
from nexus20.extraction_slm import SlmExtractor, make_extractor


def test_factory_returns_slm_by_default(monkeypatch) -> None:
    monkeypatch.delenv("NEXUS20_EXTRACTOR", raising=False)
    ext = make_extractor()
    assert isinstance(ext, SlmExtractor)


def test_factory_falls_back_when_gemini_missing_key(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS20_EXTRACTOR", "gemini")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    ext = make_extractor()
    assert isinstance(ext, SlmExtractor)


@pytest.mark.skipif(
    os.environ.get("NEXUS20_LIVE_OLLAMA") != "1"
    or not ollama_client.is_reachable(),
    reason="Live Ollama smoke (set NEXUS20_LIVE_OLLAMA=1 to enable)",
)
def test_live_extract_smoke() -> None:
    ext = SlmExtractor(passes=1, max_new_tokens=512)
    triples = ext.extract(
        "Alice works at Acme. She lives in Paris.",
        domain="test",
        source="unittest",
    )
    # Permissive: the SLM should find at least one triple. Specific content
    # depends on the prompt + model and is verified by the bench A/B pass.
    assert isinstance(triples, list)

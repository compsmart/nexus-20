"""Tests for nexus20.gemini_client.

The wrapper around google.genai. We don't hit the live API by default —
the live smoke is gated by NEXUS20_LIVE_GEMINI=1 + GOOGLE_API_KEY.
"""
from __future__ import annotations

import os

import pytest


def test_is_available_false_when_no_key(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from nexus20 import gemini_client
    assert gemini_client.is_available() is False


def test_is_available_true_when_key_and_sdk(monkeypatch) -> None:
    pytest.importorskip("google.genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-test")
    from nexus20 import gemini_client
    # cached client may already exist from a prior test; just check the
    # availability predicate.
    assert gemini_client.is_available() is True


def test_get_client_raises_without_key(monkeypatch) -> None:
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from nexus20 import gemini_client
    # Force a fresh client by clearing the module-level cache
    gemini_client._CLIENT = None
    with pytest.raises(EnvironmentError):
        gemini_client._get_client()


def test_format_contents_maps_roles(monkeypatch) -> None:
    pytest.importorskip("google.genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-test")
    from nexus20 import gemini_client
    history = [
        {"role": "user", "text": "hi"},
        {"role": "assistant", "text": "hello there"},
        {"role": "system", "text": "(ignored — system goes via config)"},
    ]
    contents = gemini_client._format_contents(history, "follow-up")
    # Should produce: user, model, user (system mapped to user since we don't
    # special-case it in history), then final user message.
    roles = [c.role for c in contents]
    assert roles[-1] == "user"
    assert "model" in roles


def test_is_transient_classifier() -> None:
    from nexus20.gemini_client import _is_transient
    assert _is_transient(Exception("HTTP 503 Unavailable"))
    assert _is_transient(Exception("RESOURCE_EXHAUSTED"))
    assert _is_transient(Exception("429 quota"))
    assert not _is_transient(Exception("permission denied"))
    assert not _is_transient(Exception("invalid argument"))


@pytest.mark.skipif(
    os.environ.get("NEXUS20_LIVE_GEMINI") != "1"
    or not os.environ.get("GOOGLE_API_KEY"),
    reason="Live Gemini smoke (set NEXUS20_LIVE_GEMINI=1 + GOOGLE_API_KEY to enable)",
)
def test_live_generate_smoke() -> None:
    from nexus20 import gemini_client
    out = gemini_client.generate(
        "Reply with the single word: PONG",
        system="You answer in exactly one word.",
        max_output_tokens=8,
    )
    assert isinstance(out, str)
    assert len(out) > 0

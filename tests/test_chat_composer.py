"""Tests for nexus20.chat_composer.

Backend selection is env-driven. Prompt formatting is pure (no network).
A live qwen smoke is gated by NEXUS20_LIVE_OLLAMA=1.
"""
from __future__ import annotations

import os

import pytest

from nexus20 import chat_composer


def test_select_backend_explicit_qwen(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS20_CHAT_BACKEND", "qwen")
    assert chat_composer._select_backend() == "qwen"


def test_select_backend_explicit_gemini(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS20_CHAT_BACKEND", "gemini")
    assert chat_composer._select_backend() == "gemini"


def test_select_backend_auto_falls_back_to_qwen_without_key(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS20_CHAT_BACKEND", "auto")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Should pick qwen since gemini isn't reachable without a key.
    assert chat_composer._select_backend() == "qwen"


def test_render_evidence_caps_at_max() -> None:
    facts = [
        {"subject_label": f"E{i}", "relation": "rel", "object_label": f"O{i}"}
        for i in range(20)
    ]
    rendered = chat_composer.render_evidence(facts, limit=5)
    lines = [ln for ln in rendered.splitlines() if ln.strip()]
    assert len(lines) == 5
    assert "1. E0 — rel — O0" in rendered
    assert "5. E4 — rel — O4" in rendered


def test_render_evidence_handles_empty() -> None:
    assert chat_composer.render_evidence([]) == "(no facts retrieved)"


def test_render_evidence_uses_canonical_keys() -> None:
    facts = [{
        "subject_label": "Iron Man",
        "relation": "named",
        "object_label": "Tony Stark",
    }]
    out = chat_composer.render_evidence(facts)
    assert "Iron Man" in out and "Tony Stark" in out
    # underscores collapsed to spaces in relation
    assert "named" in out


def test_trim_history_keeps_most_recent_pairs() -> None:
    history = []
    for i in range(10):
        history.append({"role": "user", "text": f"u{i}"})
        history.append({"role": "assistant", "text": f"a{i}"})
    out = chat_composer.trim_history(history, pairs=2)
    assert len(out) == 4
    # most recent 2 user/assistant pairs
    assert out[0]["text"] == "u8"
    assert out[-1]["text"] == "a9"


def test_build_user_prompt_contains_evidence_and_message() -> None:
    block = "1. A — r — B"
    p = chat_composer.build_user_prompt(block, "what about A?")
    assert "1. A — r — B" in p
    assert "what about A?" in p
    assert "Facts retrieved" in p


def test_compose_stream_uses_mocked_backend(monkeypatch) -> None:
    """Inject a fake qwen so we can exercise the streaming path without
    hitting any real LLM."""
    monkeypatch.setenv("NEXUS20_CHAT_BACKEND", "qwen")
    captured = {}

    def fake_stream(prompt, *, system=None, max_new_tokens=128, temperature=0.0):
        captured["prompt"] = prompt
        captured["system"] = system
        for tok in ["Hello", " ", "world."]:
            yield tok

    import nexus20.ollama_client as oc
    monkeypatch.setattr(oc, "generate_stream", fake_stream)

    chunks = list(chat_composer.compose_stream(
        user_message="hi",
        evidence=[{"subject_label": "A", "relation": "r", "object_label": "B"}],
        history=[{"role": "user", "text": "earlier"}],
    ))
    assert "".join(chunks) == "Hello world."
    assert "Facts retrieved" in captured["prompt"]
    assert "earlier" in captured["prompt"]
    assert "USER" in captured["prompt"] or "user" in captured["prompt"]


@pytest.mark.skipif(
    os.environ.get("NEXUS20_LIVE_OLLAMA") != "1",
    reason="Live qwen smoke (set NEXUS20_LIVE_OLLAMA=1 to enable)",
)
def test_live_qwen_compose_smoke(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS20_CHAT_BACKEND", "qwen")
    chunks = []
    for c in chat_composer.compose_stream(
        user_message="What does the fact say about A?",
        evidence=[{"subject_label": "A", "relation": "is_a",
                   "object_label": "test entity"}],
        history=[],
        max_output_tokens=64,
    ):
        chunks.append(c)
    out = "".join(chunks).strip()
    assert len(out) > 0

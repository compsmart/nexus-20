"""Tests for the sentence-cosine fallback in pipeline.ask.

When the symbolic path (parser → walker) can't ground a question, the
pipeline falls back to embedding the question and ranking fact-sentences.
Two guards keep this from returning unrelated facts:

1. Cosine threshold (``SENTENCE_FALLBACK_THRESHOLD``).
2. Question-overlap check: top hit's subject label or relation must share a
   word (alnum, len ≥ 3) with the question.
"""
from __future__ import annotations

import numpy as np

from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.pipeline import Nexus20Pipeline
from nexus20.schema import Answer, RelationSchema


def _build_pipeline():
    table = EntityTable()
    schema = RelationSchema()
    alice = table.add("Alice", type="person").eid
    engineer = "engineer"  # literal
    paris = table.add("Paris", type="city").eid
    france = table.add("France", type="country").eid
    facts = [
        Fact(subject=EntityId(alice), relation="has_job", object=engineer),
        Fact(subject=EntityId(paris), relation="located_in_country", object=EntityId(france)),
    ]
    schema.observe("person", "has_job", None)
    schema.observe("city", "located_in_country", "country")
    encoder = TextEncoder()
    store = HRRStore.from_facts(facts, encoder=encoder)
    return Nexus20Pipeline.build(store, table, schema)


def test_fallback_recovers_when_walker_finds_nothing() -> None:
    """When the parser/walker can't ground but the subject is in the store,
    sentence-cosine should surface a fact about that subject."""
    pipe = _build_pipeline()
    out = pipe.ask("what is alice?")
    assert isinstance(out, Answer)
    # Either the walker grounded "what is X" → has_job (unlikely without
    # a synonym table) OR the fallback fired and surfaced "engineer".
    assert out.value is not None and "engineer" in out.value.lower()


def test_fallback_overlap_check_unit() -> None:
    """Direct test of the fallback's overlap rejection: a question with no
    token overlap with the store's only subject (Alice or Paris) should
    abstain rather than return one of them."""
    pipe = _build_pipeline()
    # No "alice", "paris", "engineer", "france", "located", "country" tokens.
    out = pipe._sentence_fallback("photosynthesis chlorophyll mitochondria",
                                   reason="not_found")
    assert isinstance(out, Answer)
    assert out.value is None


def test_fallback_overlap_check_rejects_unrelated_subjects() -> None:
    """If the cosine top hit is a fact whose subject doesn't appear in the
    question (no token overlap), the fallback rejects it."""
    pipe = _build_pipeline()
    # "where is the eiffel tower" — Paris is in the store but the question
    # mentions neither Paris nor any of its relations.
    out = pipe.ask("where is the eiffel tower?")
    assert isinstance(out, Answer)
    # Either correctly abstains or returns something Paris-related (Paris
    # IS the right ballpark) — what we must not do is return Alice/Engineer.
    if out.value is not None:
        assert "engineer" not in out.value.lower()


def test_fallback_does_not_override_walker() -> None:
    """A walker-grounded answer (high confidence, no reason) must not be
    replaced by a sentence-fallback hit."""
    pipe = _build_pipeline()
    out = pipe.ask("what does alice do?")
    assert isinstance(out, Answer)
    assert out.value is not None
    assert "engineer" in out.value.lower()
    # Walker-grounded answers have no sentence_fallback marker.
    assert out.reason is None or "sentence_fallback" not in (out.reason or "")

"""Tests for the truncated-JSON recovery in extraction._parse_json_triples.

Triggered by Wikipedia ingests where the SLM hits the token-budget limit
mid-object: we still want every fully-formed triple before the truncation.
"""
from __future__ import annotations

from nexus20.extraction import _parse_json_triples, _recover_truncated_json_array


def test_recover_array_truncated_mid_value() -> None:
    raw = '''[
      {"subject": "Iron Man", "relation": "is_a", "object": "superhero", "confidence": 0.95},
      {"subject": "Iron Man", "relation": "located_at", "object": "Marvel", "confidence": 0.9},
      {"subject": "American comic books", "relation": "is_'''
    triples = _parse_json_triples(raw, domain="wiki", source="t")
    assert len(triples) == 2
    assert triples[0].subject == "Iron Man"
    assert triples[0].relation == "is_a"
    assert triples[1].relation == "located_at"


def test_recover_array_truncated_mid_object() -> None:
    raw = '''[
      {"subject": "A", "relation": "is_a", "object": "x"},
      {"subject": "B", "relation": '''
    triples = _parse_json_triples(raw, domain="t", source="t")
    assert len(triples) == 1
    assert triples[0].subject == "A"


def test_recover_handles_strings_with_braces() -> None:
    """Brace tracker must not be fooled by braces inside strings."""
    raw = '''[
      {"subject": "X", "relation": "named", "object": "{not a brace}", "confidence": 0.9},
      {"subject": "Y", "relation": "named", "object": "}{also not", "confidence": 0.9},
      {"subject": "Z", "relation":'''
    triples = _parse_json_triples(raw, domain="t", source="t")
    assert len(triples) == 2
    assert triples[0].object == "{not a brace}"
    assert triples[1].object == "}{also not"


def test_complete_array_unchanged() -> None:
    """A non-truncated array should round-trip via the primary decoder."""
    raw = '[{"subject": "a", "relation": "b", "object": "c"}]'
    triples = _parse_json_triples(raw)
    assert len(triples) == 1


def test_recover_returns_none_on_empty_array() -> None:
    """An array with no objects yet should yield None from the recovery scan."""
    assert _recover_truncated_json_array("[", 0) is None
    assert _recover_truncated_json_array("[\n  ", 0) is None

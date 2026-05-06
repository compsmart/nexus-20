"""Tests for nexus20.episode."""
from __future__ import annotations

from nexus20.episode import EpisodeBuffer, FocusEntry, is_pronominal


def test_pronoun_detection() -> None:
    assert is_pronominal("")
    assert is_pronominal("she")
    assert is_pronominal("they")
    assert is_pronominal("the company")
    assert not is_pronominal("Apple")
    assert not is_pronominal("Where")


def test_focus_stack_dedup_and_recency() -> None:
    ep = EpisodeBuffer(max_focus=5)
    ep.push_subject("ent_1", "Alice", "person")
    ep.push_subject("ent_2", "Bob", "person")
    ep.push_subject("ent_1", "Alice", "person")  # re-push
    assert [e.eid for e in ep.focus] == ["ent_1", "ent_2"]


def test_focus_stack_eviction() -> None:
    ep = EpisodeBuffer(max_focus=2)
    ep.push_subject("e1", "A", "person")
    ep.push_subject("e2", "B", "person")
    ep.push_subject("e3", "C", "person")
    assert [e.eid for e in ep.focus] == ["e3", "e2"]


def test_pronoun_type_filter() -> None:
    ep = EpisodeBuffer()
    ep.push_subject("e_city", "Paris", "city")
    ep.push_subject("e_person", "Alice", "person")
    cands = ep.candidates_for("she")
    assert cands and cands[0].eid == "e_person"


def test_pronoun_type_filter_falls_back() -> None:
    """If nothing matches the type hint, return raw stack rather than empty."""
    ep = EpisodeBuffer()
    ep.push_subject("e_city", "Paris", "city")
    cands = ep.candidates_for("she")  # no person on stack
    assert cands and cands[0].eid == "e_city"


def test_commit_turn_advances_counter() -> None:
    ep = EpisodeBuffer()
    assert ep.turn == 0
    ep.commit_turn("hi", "ok")
    assert ep.turn == 1
    assert ep.last_question == "hi"
    assert ep.last_answer == "ok"

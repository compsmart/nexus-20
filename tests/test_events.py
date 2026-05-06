"""Tests for nexus20.events EventLog (W5)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nexus20.events import EventLog, FactSpec, Provenance


def _spec(s: str, r: str, o: str, ent: bool = False) -> FactSpec:
    return FactSpec(subject=s, relation=r, object=o, object_is_entity=ent)


def test_assert_persists_and_reloads(tmp_path: Path) -> None:
    p = tmp_path / "events.jsonl"
    log = EventLog(p)
    ev = log.assert_fact(_spec("alice", "works_at", "acme", True),
                         valid_from="2024-01-15",
                         provenance=Provenance(source="test", confidence=0.9))
    assert ev.event_id.startswith("ev_")
    assert p.exists()
    # reload
    log2 = EventLog(p)
    assert len(log2.all_events()) == 1
    assert log2.all_events()[0].fact.relation == "works_at"


def test_supersede_closes_prior_window(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "events.jsonl")
    ev1 = log.assert_fact(_spec("alice", "works_at", "acme", True),
                          valid_from="2024-01-15",
                          provenance=Provenance(confidence=0.9))
    ev2 = log.supersede(_spec("alice", "works_at", "beta", True),
                        supersedes_event_id=ev1.event_id,
                        valid_from="2026-05-01",
                        provenance=Provenance(confidence=0.95))
    # in-memory: ev1.valid_to should now be set
    assert ev1.valid_to == "2026-05-01"
    assert ev2.op == "supersede"

    # current view (now) → only beta
    cur = log.current_view()
    assert len(cur) == 1
    assert cur[0].object == "beta"

    # as-of mid-2024 → only acme
    past = log.current_view("2024-06-01")
    assert len(past) == 1
    assert past[0].object == "acme"


def test_retract_drops_fact(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "events.jsonl")
    ev = log.assert_fact(_spec("x", "is_a", "thing"))
    log.retract(_spec("x", "is_a", "thing"), event_id=ev.event_id, valid_to="2026-05-06")
    cur = log.current_view()
    assert cur == []


def test_history_filters_by_subject_relation(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "events.jsonl")
    log.assert_fact(_spec("alice", "works_at", "acme", True))
    log.assert_fact(_spec("alice", "born_in", "boston"))
    log.assert_fact(_spec("bob", "works_at", "acme", True))
    h = log.history("alice")
    assert len(h) == 2
    h2 = log.history("alice", "works_at")
    assert len(h2) == 1

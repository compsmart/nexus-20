"""Tests for nexus20.conflict policy (W6)."""
from __future__ import annotations

from pathlib import Path

from nexus20.conflict import ConflictPolicy, apply_decision
from nexus20.events import EventLog, FactSpec, Provenance


def _spec(s: str, r: str, o: str, ent: bool = True) -> FactSpec:
    return FactSpec(subject=s, relation=r, object=o, object_is_entity=ent)


def test_no_prior_fact_asserts(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy()
    d = pol.decide(new_fact=_spec("alice", "located_at", "paris"),
                   new_confidence=0.9, event_log=log)
    assert d.action == "assert"


def test_higher_confidence_supersedes(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy()
    log.assert_fact(_spec("alice", "located_at", "paris"),
                    provenance=Provenance(confidence=0.7))
    d = pol.decide(new_fact=_spec("alice", "located_at", "berlin"),
                   new_confidence=0.95, event_log=log)
    assert d.action == "supersede"
    assert d.superseded_event_id is not None


def test_lower_confidence_rejected(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy(margin=0.05)
    log.assert_fact(_spec("alice", "located_at", "paris"),
                    provenance=Provenance(confidence=0.95))
    d = pol.decide(new_fact=_spec("alice", "located_at", "berlin"),
                   new_confidence=0.6, event_log=log)
    assert d.action == "reject"


def test_non_functional_relation_coexists(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy()
    log.assert_fact(_spec("alice", "knows_about", "physics"),
                    provenance=Provenance(confidence=0.9))
    d = pol.decide(new_fact=_spec("alice", "knows_about", "chemistry"),
                   new_confidence=0.8, event_log=log)
    assert d.action == "assert"  # non-functional


def test_duplicate_is_merge(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy()
    log.assert_fact(_spec("alice", "located_at", "paris"),
                    provenance=Provenance(confidence=0.9))
    d = pol.decide(new_fact=_spec("alice", "located_at", "paris"),
                   new_confidence=0.85, event_log=log)
    assert d.action == "merge"


def test_apply_decision_supersede_writes_events(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "ev.jsonl")
    pol = ConflictPolicy()
    log.assert_fact(_spec("alice", "located_at", "paris"),
                    provenance=Provenance(confidence=0.7))
    new_fact = _spec("alice", "located_at", "berlin")
    decision = pol.decide(new_fact=new_fact, new_confidence=0.9, event_log=log)
    apply_decision(decision, event_log=log, new_fact=new_fact,
                   provenance=Provenance(confidence=0.9))
    cur = log.current_view()
    assert len(cur) == 1
    assert cur[0].object == "berlin"

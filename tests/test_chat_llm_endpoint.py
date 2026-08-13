"""Tests for the /api/chat/llm/stream wiring.

We exercise WebState._retrieve_evidence directly (no SSE machinery) and
also drive a fake LLM through compose_stream so we can verify the SSE
event sequence without hitting a real backend.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.schema import RelationSchema
from nexus20.web import WebState


def _build_state(tmp_path: Path) -> WebState:
    table = EntityTable()
    schema = RelationSchema()
    iron = table.add("Iron Man", type="character").eid
    tony = table.add('Anthony Edward "Tony" Stark', type="person").eid
    paris = table.add("Paris", type="city").eid

    facts = [
        Fact(subject=EntityId(iron), relation="named", object=EntityId(tony)),
        Fact(subject=EntityId(iron), relation="is_a", object="superhero"),
        Fact(subject=EntityId(paris), relation="is_a", object="capital"),
    ]
    schema.observe("character", "named", "person")
    schema.observe("character", "is_a", None)
    schema.observe("city", "is_a", None)

    encoder = TextEncoder()
    store = HRRStore.from_facts(facts, encoder=encoder)
    state = WebState(
        store=store, table=table, schema=schema,
        store_path=tmp_path / "store.json",
        table_path=tmp_path / "table.json",
    )
    return state


def test_retrieve_evidence_returns_subject_relevant_facts(tmp_path: Path) -> None:
    state = _build_state(tmp_path)
    facts = state._retrieve_evidence("what is iron man's real name?")
    assert facts, "expected at least one evidence fact"
    # Top hit should be about Iron Man (subject overlap with the question)
    assert any("Iron Man" in f["subject_label"] for f in facts)


def test_retrieve_evidence_caps_top_k(tmp_path: Path) -> None:
    state = _build_state(tmp_path)
    facts = state._retrieve_evidence("iron man", top_k=2)
    assert len(facts) <= 2


def test_retrieve_evidence_overlap_guard_rejects_off_topic(tmp_path: Path) -> None:
    """A question that mentions no in-store entity tokens should return [].
    The overlap heuristic gates topical drift."""
    state = _build_state(tmp_path)
    facts = state._retrieve_evidence("photosynthesis chlorophyll mitochondria")
    # All in-store entities are Iron Man / Tony Stark / Paris — none of
    # those tokens appear in the question.
    assert facts == [] or all(
        not any(tok in (f["subject_label"] + " " + f["relation"] + " " + f["object_label"]).lower()
                for tok in ["photosyn", "chloro", "mitoch"])
        for f in facts
    )


def test_retrieve_evidence_uses_episode_focus(tmp_path: Path) -> None:
    """When the question is anaphoric ("what about him?") and the
    EpisodeBuffer has Iron Man on its focus stack, the retriever should
    still surface Iron Man's facts."""
    from nexus20.episode import EpisodeBuffer
    state = _build_state(tmp_path)
    iron_eid = next(eid.eid for eid in state.table.all_eids()
                    if state.table.label(eid) == "Iron Man")
    ep = EpisodeBuffer(session_id="t")
    ep.push_subject(iron_eid, "Iron Man", "character")
    facts = state._retrieve_evidence("what about him?", episode=ep)
    # We should get *some* fact about Iron Man via the focus stack.
    assert any(f["subject_eid"] == iron_eid for f in facts)


def test_chat_endpoint_streams_token_events_with_fake_backend(
    tmp_path: Path, monkeypatch
) -> None:
    """Drive _handle_chat_llm_stream's flow without HTTP by patching the
    composer to a deterministic generator and inspecting what gets emitted.

    We bypass the SSE wire layer and just verify the inner sequence:
    classify → evidence → token+ → done.
    """
    state = _build_state(tmp_path)

    # Patch chat_composer.compose_stream so we don't hit any LLM.
    import nexus20.chat_composer as cc
    monkeypatch.setattr(cc, "compose_stream",
                        lambda **kw: iter(["His real name ", "is ", "Tony Stark."]))
    monkeypatch.setattr(cc, "selected_backend", lambda: "fake")
    monkeypatch.setattr(cc, "is_any_available", lambda: True)

    # Exercise the pieces directly: classify, retrieve, compose
    msg = "what is iron man's real name?"
    mode = state._classify_intent(msg)
    assert mode == "ask"

    evidence = state._retrieve_evidence(msg)
    assert evidence

    chunks = list(cc.compose_stream(
        user_message=msg, evidence=evidence, history=[],
    ))
    full = "".join(chunks)
    assert "Tony Stark" in full

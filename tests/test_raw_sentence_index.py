from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityTable
from nexus20.router import RawSentenceIndex


def _build():
    table = EntityTable()
    apple = table.add("Apple Inc", type="company")
    cupertino = table.add("Cupertino", type="city")
    california = table.add("California", type="state")
    tim = table.add("Tim Cook", type="person")
    facts = [
        Fact(apple, "headquartered_in", cupertino),
        Fact(apple, "ceo_is", tim),
        Fact(cupertino, "located_in_state", california),
    ]
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore.from_facts(facts, encoder=encoder, dim=128)
    idx = RawSentenceIndex(store=store, table=table, encoder=encoder)
    return idx, table, apple, cupertino, california, tim


def test_route_returns_hits():
    idx, _table, apple, cupertino, _, _ = _build()
    hits = idx.route("Where is Apple headquartered?", top_k=5)
    assert len(hits) >= 1
    best = hits[0]
    assert best.fact.subject.eid == apple.eid
    assert best.fact.relation == "headquartered_in"
    assert best.fact.object.eid == cupertino.eid


def test_route_from_subjects_filters():
    idx, _table, apple, cupertino, _, _ = _build()
    hits = idx.route_from_subjects([apple.eid], "Who runs Apple?", top_k=5)
    assert len(hits) >= 1
    assert all(h.fact.subject.eid == apple.eid for h in hits)


def test_route_from_subjects_returns_empty_for_unknown():
    idx, *_ = _build()
    hits = idx.route_from_subjects(["nonexistent_eid"], "question?", top_k=5)
    assert hits == []


def test_route_returns_empty_for_empty_store():
    table = EntityTable()
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore(encoder=encoder, dim=128)
    idx = RawSentenceIndex(store=store, table=table, encoder=encoder)
    assert idx.route("anything", top_k=5) == []


def test_matrix_is_l2_normalized():
    idx, *_ = _build()
    import numpy as np
    norms = np.linalg.norm(idx._matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

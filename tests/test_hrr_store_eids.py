from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityTable


def _store():
    table = EntityTable()
    alice = table.add("Alice")
    designer = table.add("Designer")
    teacher = table.add("Teacher")
    facts = [
        Fact(subject=alice, relation="has_job", object=designer),
        Fact(subject=alice, relation="has_job", object=teacher),
    ]
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore.from_facts(facts, encoder=encoder, dim=128)
    return store, table, alice, designer, teacher


def test_set_valued_probe_returns_all_jobs():
    store, _table, alice, designer, teacher = _store()
    hits = store.set_valued_probe(alice, "has_job")
    values = {v for v, _ in hits}
    assert designer.eid in values and teacher.eid in values


def test_two_alices_dont_collide():
    table = EntityTable()
    a1 = table.add("Alice")
    a2 = table.add("Alice")
    designer = table.add("Designer")
    teacher = table.add("Teacher")
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore.from_facts(
        [
            Fact(subject=a1, relation="has_job", object=designer),
            Fact(subject=a2, relation="has_job", object=teacher),
        ],
        encoder=encoder,
        dim=128,
    )
    assert {v for v, _ in store.set_valued_probe(a1, "has_job")} == {designer.eid}
    assert {v for v, _ in store.set_valued_probe(a2, "has_job")} == {teacher.eid}

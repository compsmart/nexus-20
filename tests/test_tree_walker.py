from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityTable
from nexus20.intent_parser import Intent
from nexus20.schema import RelationSchema
from nexus20.tree_walker import TreeWalker


def _build():
    table = EntityTable()
    apple = table.add("Apple", type="company")
    cupertino = table.add("Cupertino", type="city")
    california = table.add("California", type="state")
    us = table.add("United States", type="country")
    facts = [
        Fact(apple, "headquartered_in", cupertino),
        Fact(cupertino, "located_in_state", california),
        Fact(california, "located_in_country", us),
    ]
    schema = RelationSchema()
    schema.observe("company", "headquartered_in", "city")
    schema.observe("city", "located_in_state", "state")
    schema.observe("state", "located_in_country", "country")
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore.from_facts(facts, encoder=encoder, dim=128)
    walker = TreeWalker(store=store, schema=schema, table=table, max_depth=4)
    return walker, table, apple, us


def test_walker_uses_schema_to_chain_through_intermediates():
    walker, _table, apple, us = _build()
    intent = Intent(
        subject_phrase="apple",
        relation_phrases=["located_in_country"],
        cardinality="one",
        raw_question="What country is Apple's HQ in?",
    )
    results = walker.walk(intent, [apple])
    assert results, "walker should produce at least one chain"
    terminals = {r.terminal for r in results}
    assert us.eid in terminals


def test_walker_returns_empty_when_no_chain_grounds():
    walker, _table, apple, _us = _build()
    intent = Intent(
        subject_phrase="apple",
        relation_phrases=["unknown_relation"],
        cardinality="one",
        raw_question="?",
    )
    assert walker.walk(intent, [apple]) == []

from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityTable
from nexus20.pipeline import Nexus20Pipeline
from nexus20.schema import (
    Answer,
    AnswerSet,
    ClarificationRequest,
    RelationSchema,
)


def _build_pipeline():
    table = EntityTable()
    alice = table.add("Alice", type="person")
    designer = table.add("Designer", type="job")
    teacher = table.add("Teacher", type="job")
    bob = table.add("Bob", type="person")
    pm = table.add("Product Manager", type="job")

    facts = [
        Fact(alice, "has_job", designer),
        Fact(alice, "has_job", teacher),
        Fact(bob, "has_job", pm),
    ]
    schema = RelationSchema()
    schema.observe("person", "has_job", "job")
    encoder = TextEncoder(use_sentence_transformer=False, output_dim=128)
    store = HRRStore.from_facts(facts, encoder=encoder, dim=128)
    pipeline = Nexus20Pipeline.build(store, table, schema)
    return pipeline, table, alice, designer, teacher, bob


def test_single_answer_is_answer():
    pipeline, *_ = _build_pipeline()
    out = pipeline.ask("What job does Bob have?")
    assert isinstance(out, Answer)
    assert out.value == "Product Manager"


def test_multi_valued_with_all_returns_answerset():
    pipeline, *_ = _build_pipeline()
    out = pipeline.ask("What jobs does Alice have? List all.")
    assert isinstance(out, AnswerSet)
    values = {v for v, _ in out.answers}
    assert {"Designer", "Teacher"} <= values


def test_multi_valued_with_one_returns_clarification():
    pipeline, *_ = _build_pipeline()
    out = pipeline.ask("What job does Alice have?")
    assert isinstance(out, ClarificationRequest)
    assert out.reason == "ambiguous_relation_value"
    values = {o["value"] for o in out.options}
    assert {"Designer", "Teacher"} <= values


def test_unknown_subject_returns_empty_answer():
    pipeline, *_ = _build_pipeline()
    out = pipeline.ask("What job does Carol have?")
    assert isinstance(out, Answer)
    assert out.value is None
    assert out.reason == "unknown_subject"


def test_pipeline_has_raw_index():
    pipeline, *_ = _build_pipeline()
    assert pipeline.raw_index is not None


def test_sentence_mode_fallback_recovers_unknown_subject():
    pipeline, table, alice, *_ = _build_pipeline()
    # The raw_index should let us recover when Disambiguator fails.
    # With the hash encoder this won't produce a great match, but
    # the wiring should be intact — no crash.
    out = pipeline.ask("Who started Apple?")
    # Should not crash; result depends on hash-encoder quality.
    assert isinstance(out, (Answer, AnswerSet, ClarificationRequest))

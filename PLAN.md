# NEXUS-20 — Entity-Event Layer over HRR

Phase 0+A implementation. See `C:\Users\compsmart\.claude\plans\rosy-waddling-quilt.md` for the full multi-phase plan.

## What shipped (Phase 0+A)

- **Stable opaque entity IDs** (`nexus20/ids.py`) — two entities sharing a surface name (Alice Smith vs Alice Jones) get distinct EIDs and independent HRR vectors.
- **EID-keyed HRR store with set-valued probe** (`nexus20/hrr_store.py`) — `set_valued_probe(subject, relation)` returns *all* objects above a calibrated threshold, not just argmax. Multi-valued facts (Alice has 2 jobs) are first-class.
- **Relation schema** (`nexus20/schema.py`) — typed relation graph built at ingest from observed `(subject_type, predicate, object_type)` triples; `transitive_paths` BFS finds chains generically.
- **Iterative tree walker** (`nexus20/tree_walker.py`) — D-3164 sequential method on HRR. Parser-suggested relations are consumed one hop at a time; missing intermediates are filled by schema-walk; failed lexical relations fall back to cosine match against the relations actually available on the current node.
- **Intent parser** (`nexus20/intent_parser.py`) — extracts `(subject_phrase, relation_phrases, time_phrase, cardinality)`. No chain planning, no benchmark-specific shortcut tables.
- **Disambiguator** (`nexus20/disambiguator.py`) — exact alias lookup with embedding-cosine fallback for paraphrase / alias resolution (USA↔United States, etc).
- **Pipeline** (`nexus20/pipeline.py`) — returns `Answer | AnswerSet | ClarificationRequest`. `cardinality="all"` returns AnswerSet directly; `cardinality="one"` over a multi-valued result triggers `ClarificationRequest`.
- **Bench wiring** — `bench/adapters/nexus20_adapter.py` (no alias leakage), `bench/slm/shims.py::GemmaN20Reader`, runner / report registered.

## What's NOT here yet (later phases)

- Event log + temporal validity (Phase B)
- Conflict resolution + provenance through SLM answers (Phase C)
- New bench suites for identity / temporal / clarification (Phase D — needs lab-specced datasets)

## Bench results — Phase 0+A standalone

Honest comparison vs nexus-19 (n19 also re-run with cheats removed):

| Suite | n19 standalone | **n20 standalone** | n18 standalone |
|---|---|---|---|
| S1 basic recall | 100.0% | **90.0%** | 100.0% |
| S2 paraphrase | 89.2% | **70.8%** | 93.3% |
| S3 aliases | 81.8% | **45.5%** | 81.8% |
| S4 relation synonyms | 95.0% | **55.0%** | 80.0% |
| **S5 multi-hop & reasoning** | **15.4%** | **53.8%** | 23.1% |
| S6 multi-turn | 70.6% | **29.4%** | 64.7% |

Headline result: S5 from 15.4% (n19 honest) → 53.8% (n20). The iterative tree walker recovers the bulk of the multi-hop gap left by n19's deleted shortcut tables. This validates D-3164's sequential-hop direction on the HRR backbone — the lab finding now has a second architecture confirming it.

S6 multi-turn collapsed because the n19 baseline had a hardcoded entity alias table (Tim Cook → tim_cook etc.) that doubled as an anaphora helper. n20's pipeline doesn't carry conversational state across turns yet — that's a Phase B/C concern.

S3/S4 below n19 baseline because n19's parser had a hand-curated synonyms table (`headquartered_in`: ["headquartered", "hq", "based", "main office", ...]). n20 derives aliases generically from the relation name + cosine fallback over actually-available relations. A small lab-validated synonym resource would close most of this gap without re-introducing benchmark-specific shortcuts.

## How to run

```powershell
cd D:\ai\agents\nexus-20
python -m pytest tests/ -q

cd D:\ai\agents\nexus-bench
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6,s7,s8 --mode standalone --in-process
$env:BENCH_SLM_BACKEND="qwen"
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6 --mode slm --in-process
python -m bench.report
```

## Decisions log

- New system (not in-place evolution of nexus-19) — keeps n19 as a frozen baseline for the report.
- Phase 0 (eids) bundled with Phase A (tree walker) — single bench-visible delta.
- Lab-specs new bench datasets for identity/temporal/clarification (Phase D) before we author them.

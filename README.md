# Nexus-20

Entity-structured Holographic Reduced Representation (HRR) memory with an iterative tree walker for multi-hop reasoning.

Nexus-20 is one of five memory architectures in the [`nexus-bench`](../nexus-bench) suite (alongside Nexus-16 through Nexus-19). It combines an HRR superposition store with stable opaque entity IDs, a typed relation schema, and a sequential-hop tree walker that fills missing intermediate relations from schema BFS. Multi-valued facts ("Alice has two jobs") are first-class: `set_valued_probe` returns every object above a calibrated similarity threshold, not just argmax.

## Architecture

| Component | File | Role |
|---|---|---|
| EntityTable | `nexus20/ids.py` | Stable opaque EIDs — two entities sharing a surface name get distinct vectors |
| HRRStore | `nexus20/hrr_store.py` | Per-subject HRR superposition + `fact_index` exact lookup + FAISS-backed unbind decode |
| RelationSchema | `nexus20/schema.py` | Typed relation graph; `transitive_paths` BFS for chain discovery |
| TreeWalker | `nexus20/tree_walker.py` | D-3164 sequential-hop walker; parser hints consumed one hop at a time, schema fills gaps |
| IntentParser | `nexus20/intent_parser.py` | Extracts `(subject_phrase, relation_phrases, time_phrase, cardinality)` — lexical priority, cosine fallback when empty |
| Disambiguator | `nexus20/disambiguator.py` | Surface→EID with embedding-cosine fallback for paraphrase/alias resolution |
| FactRouter | `nexus20/router.py` | Sentence-level retrieval over fact triples; used by parser/walker fallbacks |
| Pipeline | `nexus20/pipeline.py` | Orchestrator. Returns `Answer | AnswerSet | ClarificationRequest`. Carries optional conversation context for multi-turn. |
| ExtractiveReader | `nexus20/reader.py` | Default standalone reader; replaceable with an SLM shim for `mode="slm"` |

### Query flow

```
ask(question)
  ↓
IntentParser.parse        → subject_phrase, relation_phrases, cardinality
  ↓
Disambiguator.resolve     → root EIDs (cached across queries)
  ↓
TreeWalker.walk           → set of completed chains
  ├─ for each suggested relation, try fact_index → unbind → schema-walk
  ├─ beam=4, max_depth=4, per-walk unbind cache
  └─ chain only "completed" once ALL suggested relations consumed
  ↓
Pipeline collapse         → Answer | AnswerSet | ClarificationRequest
```

## Latest benchmark results (2026-05-05, standalone)

| Suite | EM | Notes |
|---|---|---|
| S1 Basic Recall | 85.0% | |
| S2 Paraphrase | 75.0% | |
| S3 Aliases | 45.5% | |
| S4 Relation Synonyms | 70.0% | |
| **S5 Multi-Hop** | **57.7%** | 3-hop and 4-hop both at 100% |
| S6 Multi-Turn | 29.4% | |
| S7 Scalability N=1000 | 90.0% EM, **29.2 ms p95** | |
| S8 Learning Curve | 95.0% final EM | |

Nexus-20's distinguishing strength is multi-hop reasoning: the tree walker is currently the only system in the suite that achieves 100% on 3-hop and 4-hop chains in standalone mode (no LLM reader). See `../nexus-bench/results/report.md` for cross-system comparison.

## Install

```powershell
cd D:\ai\agents\nexus-20
pip install -r requirements.txt
```

Requirements: `numpy`, `scipy`, `scikit-learn`, `sentence-transformers`, `torch`, `faiss-cpu`. The MiniLM-L6-v2 model is downloaded on first use.

## Usage

```python
from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.pipeline import Nexus20Pipeline
from nexus20.schema import RelationSchema

table = EntityTable()
schema = RelationSchema()
apple = table.add("apple", type="company").eid
cupertino = table.add("cupertino", type="city").eid

facts = [Fact(subject=EntityId(apple), relation="headquartered_in", object=EntityId(cupertino))]
schema.observe("company", "headquartered_in", "city")

encoder = TextEncoder()
store = HRRStore.from_facts(facts, encoder=encoder)
pipeline = Nexus20Pipeline.build(store, table, schema)

result = pipeline.ask("Where is Apple headquartered?")
print(result)  # Answer(value='cupertino', confidence=1.0, ...)
```

For multi-turn dialogue, pass a `ConversationContext` across calls:

```python
from nexus20.pipeline import ConversationContext

ctx = ConversationContext()
pipeline.ask("What is the capital of France?", conversation=ctx)  # → 'paris'
pipeline.ask("What currency do they use?", conversation=ctx)      # → resolves "they" via ctx
```

## Tests

```powershell
python -m pytest tests/ -q
```

## Running the benchmark

From the bench directory:

```powershell
cd D:\ai\agents\nexus-bench
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6,s7,s8 --mode standalone

# With an SLM reader (Qwen via Ollama):
$env:BENCH_SLM_BACKEND = "qwen"
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6 --mode slm
```

Results land in `nexus-bench/results/raw/` as per-(system, suite, mode) JSON files.

## Performance notes

- The Disambiguator caches its EID matrix on the Pipeline and only rebuilds when the entity table grows. Without this cache, every `ask()` re-encodes every entity label via MiniLM (~3.7 s on a 1651-entity corpus). With the cache, p95 latency at N=1000 is sub-30 ms.
- The TreeWalker uses a per-walk unbind cache, so repeated `(subject, relation)` probes across beam branches in the same query don't re-run FFT unbind + cosine decode.
- `RelationSchema.transitive_paths` is memoized on `(from_type, target_predicate, max_len)`; the cache invalidates only on `observe()` (i.e., new typed edges).
- FAISS (`IndexFlatIP`) backs `_decode_topk` once the target set exceeds 256 vectors. At small scales numpy/BLAS is competitive; FAISS is there for headroom.

## Not yet implemented

The following are planned phases not in the current build:

- **Phase B** — event log + temporal validity (point-in-time queries, fact deprecation)
- **Phase C** — conflict resolution and provenance threading through SLM answers
- **Phase D** — new bench suites for identity, temporal reasoning, and clarification UX

See `PLAN.md` for the multi-phase roadmap.

## Layout

```
nexus-20/
├── nexus20/         # library code (importable as `nexus20`)
├── tests/           # pytest unit tests
├── scripts/         # ad-hoc utilities
├── eval/            # evaluation harness scaffolding
├── PLAN.md          # phase roadmap
└── requirements.txt
```

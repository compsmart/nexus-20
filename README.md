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
| **EpisodeBuffer** | `nexus20/episode.py` | Per-session focus stack; pronoun → EID via type-filtered candidates (W3) |
| **EventLog** | `nexus20/events.py` | Append-only JSONL with valid-time `assert/supersede/retract`; `current_view(as_of)` for point-in-time queries (W5) |
| **ConflictPolicy** | `nexus20/conflict.py` | F2 confidence-weighted supersede on functional relations (W6) |
| **SlmExtractor** | `nexus20/extraction_slm.py` | Free-text → triples via local Ollama (default `qwen36-text`); 1-pass or 2-pass, constrained-vocab prompts (W1) |
| **OllamaClient** | `nexus20/ollama_client.py` | Stdlib-only HTTP client to a local Ollama server |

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

## Latest benchmark results (2026-05-06, standalone, arctic-embed-s default)

| Suite | EM | vs MiniLM | Notes |
|---|---|---|---|
| S1 Basic Recall | **90.0%** | +5.0 pp | |
| S2 Paraphrase | **80.0%** | +5.0 pp | |
| S3 Aliases | 45.5% | jitter | flips ±9 pp run-to-run at tie-break boundary |
| S4 Relation Synonyms | 70.0% | 0 | |
| S5 Multi-Hop | 50.0% | -7.7 pp | 3-hop and 4-hop both **still 100%**; loss is in reasoning sub-suites |
| S6 Multi-Turn | 29.4% | 0 | not affected by encoder swap |
| S7 Scalability N=1000 | (re-run pending) | | |
| S8 Learning Curve | (re-run pending) | | |

Bake-off detail in [`../nexus-bench/results/W4_embedding_compare.md`](../nexus-bench/results/W4_embedding_compare.md). To roll back to MiniLM, set `NEXUS20_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2`.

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

### Multi-turn dialogue

Two layers, in order of preference:

```python
# Preferred: rich focus stack with pronoun-typing (W3)
from nexus20.episode import EpisodeBuffer

ep = EpisodeBuffer(session_id="user42")
pipeline.ask("Who is the CEO of Apple?", episode=ep)        # → 'tim cook'
pipeline.ask("Where does he live?", episode=ep)             # 'he' → tim_cook (person-typed)
pipeline.ask("What about the company itself?", episode=ep)  # 'the company' → apple

# Legacy single-slot fallback (still supported)
from nexus20.pipeline import ConversationContext
ctx = ConversationContext()
pipeline.ask("What is the capital of France?", conversation=ctx)
pipeline.ask("What currency do they use?", conversation=ctx)
```

`EpisodeBuffer` keeps a bounded LRU stack of recent subjects and answers, type-filters candidates against the parser's relation hints, and handles "he/she/they/it/the company/the city/…" as well as empty subject phrases.

### Free-text ingestion (no Gemini key needed)

```python
from nexus20.extraction_slm import SlmExtractor   # default: qwen36 via Ollama

ext = SlmExtractor(passes=2)                      # or 1 for the fast path
triples = ext.extract("Alice works at Acme. She is 38. Bob is her manager.")
# → [(Alice, located_at, Acme), (Alice, measured_as, 38), (Alice, is_part_of, Bob)]
```

Switch extractor via env: `NEXUS20_EXTRACTOR=slm` (default) or `NEXUS20_EXTRACTOR=gemini`. Override SLM model with `NEXUS20_OLLAMA_MODEL` and host with `NEXUS20_OLLAMA_HOST`.

### Realtime chat ingest

```powershell
python -m nexus20.web --port 8768
```

`POST /api/chat` with `{ "message": "...", "session_id": "...", "mode": "auto" }`. The hybrid intent classifier routes statements to the extractor and questions to the query path; the same `EpisodeBuffer` is threaded across turns automatically. Existing endpoints (`/api/ingest/text`, `/api/query`) still work.

### Temporal + conflict (opt-in)

Set `NEXUS20_TEMPORAL=1` to enable the event log + conflict policy:

```python
import os; os.environ["NEXUS20_TEMPORAL"] = "1"
# Subsequent ingests run through ConflictPolicy + EventLog at data/events.jsonl.
# Functional relations (located_at, ceo_of, born_in, …) supersede by confidence;
# non-functional relations (knows_about, has_object, …) coexist.
```

Query the past via the EventLog directly (pipeline-level `as_of=` is wired in W5/B-2):

```python
from nexus20.events import EventLog
log = EventLog("nexus20/data/events.jsonl")
log.current_view("2024-06-01")    # facts as of that date
log.history(subject="ent_0042")   # full timeline for an entity
```

### MCP server (Claude Desktop, GPT, any MCP client)

```powershell
python -m nexus20_mcp.server   # stdio
```

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "nexus20": {
      "command": "python",
      "args": ["-m", "nexus20_mcp.server"],
      "cwd": "D:/ai/agents/nexus-20"
    }
  }
}
```

Tools exposed: `memory.ingest_text`, `memory.ingest_url`, `memory.ask`, `memory.chat`, `memory.list_entities`, `memory.list_facts`, `memory.add_fact`, `memory.update_fact`, `memory.forget_fact`, `memory.history`.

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

## Phase status

| Phase | Scope | Status |
|---|---|---|
| **0 + A** | Opaque EIDs, set-valued probe, schema BFS, tree walker, lexical-priority parser | Shipped |
| **B (W1)** | SLM-driven extractor (qwen via Ollama) | Shipped 2026-05-06 |
| **B (W2)** | Realtime chat ingest (`/api/chat`) | Shipped 2026-05-06 |
| **B (W3)** | EpisodeBuffer focus-stack anaphora | Shipped 2026-05-06 (bench-side wiring still needed to lift S6 numbers) |
| **B (W4)** | Encoder env-driven swap (bge / e5 / nomic / arctic) | Hooks shipped 2026-05-06; bake-off pending |
| **B (W5)** | Event log + valid-time current view | Shipped 2026-05-06 (opt-in via `NEXUS20_TEMPORAL=1`) |
| **C (W6)** | Confidence-weighted conflict resolution | Shipped 2026-05-06 (opt-in via `NEXUS20_TEMPORAL=1`) |
| **C (W10)** | MCP server (10 tools, stdio) | Shipped 2026-05-06 |
| **C (W7)** | Salience / forgetting / compression | Hooks only |
| **C (W8)** | Letta-style tool surface | Folded into W10 |
| **C (W9)** | Procedural / preference memory | Blocked on lab spec |
| **D** | New bench suites — S9 temporal, S10 conflict, S11 episode | Datasets not yet authored |

See [`PLAN.md`](PLAN.md) for the original Phase 0+A plan and [`PLAN_PHASE_B_C.md`](PLAN_PHASE_B_C.md) for the B+C umbrella plan with all 10 workstream options. The matching test plan is [`TEST_PLAN_PHASE_B_C.md`](TEST_PLAN_PHASE_B_C.md). Regression check from the 2026-05-06 implementation drop: [`results_phase_bc_baseline.md`](results_phase_bc_baseline.md).

## Layout

```
nexus-20/
├── nexus20/                    # library code (importable as `nexus20`)
│   ├── encoder.py              # TextEncoder — env-driven via NEXUS20_EMBED_MODEL
│   ├── episode.py              # EpisodeBuffer (W3)
│   ├── events.py               # EventLog (W5)
│   ├── conflict.py             # ConflictPolicy F2 (W6)
│   ├── extraction.py           # GeminiExtractor (legacy)
│   ├── extraction_slm.py       # SlmExtractor (W1)
│   ├── ollama_client.py        # tiny Ollama HTTP client
│   ├── web.py                  # HTTP API incl. /api/chat (W2)
│   └── ...
├── nexus20_mcp/                # MCP server (W10)
│   └── server.py
├── tests/                      # pytest unit tests (31 + 1 live-Ollama gate)
├── scripts/                    # refit_encoder.py for ZCA after model swap
├── PLAN.md                     # Phase 0+A roadmap (shipped)
├── PLAN_PHASE_B_C.md           # B+C umbrella plan (10 workstreams × 2-3 options)
├── TEST_PLAN_PHASE_B_C.md      # before/after rubric, regression gates
└── requirements.txt
```

## Environment variables

| Var | Default | Effect |
|---|---|---|
| `NEXUS20_EXTRACTOR` | `slm` | `slm` (qwen via Ollama) or `gemini` (legacy) |
| `NEXUS20_OLLAMA_MODEL` | `qwen36-text` | Ollama model id for SLM extractor / chat classifier |
| `NEXUS20_OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `NEXUS20_EXTRACT_PASSES` | `2` | 1 or 2 — A2 vs A1 from the plan |
| `NEXUS20_EXTRACT_JSON_MODE` | `0` | `1` to use Ollama `format=json` |
| `NEXUS20_EMBED_MODEL` | `Snowflake/snowflake-arctic-embed-s` | Override embedding model (was `all-MiniLM-L6-v2` pre-2026-05-06) |
| `NEXUS20_EMBED_RAW_DIM` | `384` | Must match the chosen model's output dim |
| `NEXUS20_EMBED_PREFIX_Q` / `_D` | empty | E5-style query/passage prefixes |
| `NEXUS20_TEMPORAL` | `0` | `1` enables EventLog + ConflictPolicy at ingest |
| `NEXUS20_STORE_PATH` / `_TABLE_PATH` | `nexus20/data/...` | MCP server overrides |

# NEXUS-20 — Entity-Structured HRR + Iterative Tree Walker

**The approach in one sentence:** the same holographic substrate as Nexus-19, but facts are keyed by *opaque entity IDs* rather than surface strings, and multi-hop chains are walked **one hop at a time** — with a data-driven relation schema filling in the hops the parser didn't name.

NEXUS-20 is the fifth of five independent AI memory architectures (NEXUS-16 through NEXUS-20). Each takes a different bet on how to store, retrieve, and reason over facts. This one takes the *entity-structured* bet: identity is separated from naming, and reasoning is an incremental walk rather than a single algebraic step.

## How the five differ

| | [Nexus-16](https://github.com/compsmart/nexus-16) | [Nexus-17](https://github.com/compsmart/nexus-17) | [Nexus-18](https://github.com/compsmart/nexus-18) | [Nexus-19](https://github.com/compsmart/nexus-19) | **Nexus-20** |
|---|---|---|---|---|---|
| **Core idea** | Knowledge graph + BM25 | SDM + HSM gate + FactGraph | Additive-key triple store | HRR FactGraph | **Entity-structured HRR + tree walker** |
| **A fact is** | an edge in a typed multigraph | a distributed vector in hash-indexed cells | `k = e(s) + e(p)` → `v = e(o)` | `bind(s ⊛ r ⊛ o)` summed into one vector | **the same, but keyed by opaque entity ID** |
| **Retrieval** | edge traversal + BM25 | content-addressable hash recall | cosine-NN over additive keys | sequential algebraic unbind | **iterative tree walk + set-valued probe** |
| **Multi-hop** | iterative graph walk | mixed replay across FactGraph | beam search via key subtraction | one-shot unbind chain | **hop-at-a-time, schema BFS fills gaps** |
| **Handles homographs** | no | no | no | no | **yes — surface name ≠ identity** |
| **Multi-valued facts** | no | no | no | no | **yes — first-class** |
| **Standalone 3-hop / 4-hop** | — | — | 0% / 100% | 50% / — | **100% / 100%** |

In one line each:

- **Nexus-16** — *symbolic*. Cheap, transparent, durable; multi-hop leans on the reader.
- **Nexus-17** — *neural-composite*. Strongest multi-hop when paired with a reader.
- **Nexus-18** — *algebraic*. The most accurate out-of-box retriever of the five.
- **Nexus-19** — *holographic*. Best scalability: 100% EM at 1000 facts.
- **Nexus-20** — *entity-structured*. **The only system of the five to reach 100% on 3-hop and 4-hop chains standalone**, with no LLM in the loop.

## The distinctive bets

Nexus-20 shares Nexus-19's HRR substrate and changes three things.

**1. Opaque entity IDs.** Every entity gets a stable `ent_00042`-style ID; the surface strings that refer to it are aliases attached to that ID. Two entities that happen to share a name get distinct vectors, and "AAPL" and "Apple Inc" resolve to the same one. Nexus-19 keys on the string and cannot do either.

**2. Sequential tree walking (D-3164).** Nexus-19's one-shot unbind either gets the whole relation sequence right or returns noise — which is why a reader gives it **zero** lift on multi-hop. Nexus-20 consumes parser hints one hop at a time, and where the parser didn't name an intermediate relation, a `RelationSchema` BFS over observed type signatures fills it in. A chain is only "completed" once every suggested relation has been consumed. That's what turns 3-hop and 4-hop from a coin flip into a floor.

**3. Multi-valued facts are first-class.** "Alice has two jobs" is not a conflict to resolve. `set_valued_probe` returns every object above a calibrated similarity threshold rather than argmax, and the pipeline returns `Answer | AnswerSet | ClarificationRequest` — asking which of several candidates you meant is a designed outcome, not a failure.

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

## Latest benchmark results (2026-05-06)

Arctic-embed-s default; sentence-cosine fallback in `pipeline.ask`; SLM reader actively wired in `Nexus20Adapter.query`.

### Standalone

| Suite | EM | vs MiniLM baseline | Notes |
|---|---|---|---|
| S1 Basic Recall | **93.3%** | +8.3 pp | |
| S2 Paraphrase | **95.0%** | +20.0 pp | |
| S3 Aliases | **72.7%** | +27.2 pp | |
| S4 Relation Synonyms | **90.0%** | +20.0 pp | |
| S5 Multi-Hop | 50.0% | -7.7 pp | 3-hop and 4-hop both **100%**; reasoning sub-suites soft, addressed by SLM mode |
| S6 Multi-Turn | 29.4% | 0 | not affected by encoder swap |

### SLM-backed (Qwen3.6-35B-A3B, S5 only — re-measured 2026-05-06)

| Sub-suite | Standalone | SLM | Δ |
|---|---|---|---|
| **S5 overall** | **50.0%** | **80.8%** | **+30.8 pp** |
| 2-hop | 33% | 75% | +42 pp |
| **3-hop** | **100%** | **100%** | floor holds |
| **4-hop** | **100%** | **100%** | floor holds |
| abstain | 67% | **100%** | +33 pp |
| commonality | 67% | **100%** | +33 pp |
| comparison | 33% | 67% | +34 pp |
| negation | 50% | 50% | 0 (hardest case) |

Reader path: walker chain + top-K cosine neighbors of resolved subjects, fed to `GemmaN20Reader.answer`. S1/S2/S3/S4/S6 SLM-mode results are pre-rewire and pending re-measurement.

To roll back to MiniLM, set `NEXUS20_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2`.

Nexus-20's distinguishing strength is multi-hop reasoning: the tree walker is the only system of the five that achieves 100% on 3-hop and 4-hop chains in standalone mode, with no LLM reader.

## Install

```powershell
pip install -r requirements.txt
copy .env.example .env      # then put your Gemini key in it
python scripts/run_demo.py
```

## Running fully hosted on Gemini

Both model-dependent roles have Gemini backends, so nothing runs locally and nothing is downloaded — the point being that a web server can host this without GPU or model weights.

`.env` (gitignored):

```
GOOGLE_API_KEY=your-key-here
NEXUS20_EMBED_PROVIDER=gemini          # gemini | st
NEXUS20_EMBED_MODEL=gemini-embedding-001
NEXUS20_EMBED_DIM=384                  # Matryoshka truncation
NEXUS20_READER=gemini                  # gemini | extractive | none
NEXUS20_LLM_MODEL=gemini-2.5-flash-lite
```

`NEXUS20_EMBED_DIM=384` matters. `gemini-embedding-001` supports Matryoshka output truncation, so requesting 384 dimensions matches exactly the `raw_dim` that the ZCA whitening and the fixed random projection into HRR space were built around — **Gemini slots in without touching the HRR substrate.** Change it and you must set `raw_dim` to match and re-fit ZCA (`scripts/refit_encoder.py`).

`GEMINI_API_KEY` is accepted as an alias, and real environment variables take precedence over the file. Embeddings are cached on disk (`~/.cache/nexus20/`), so a restart doesn't re-bill the corpus. With no key configured everything falls back to the local sentence-transformer, and then to hashed n-grams so unit tests run with neither a key nor a download.

The reader is a strict improvement, never a regression: if Gemini declines or errors, the answer falls back to the tail of the walked chain — the extractive baseline.

## The demo corpus

`nexus20/data/store.json` + `table.json` ship with the repo: 26 entities and 33 facts, compiled from the human-readable source at `nexus20/data/demo_corpus.json`. No build step — clone and run.

```powershell
python scripts/run_demo.py                     # canned question set
python scripts/run_demo.py --repl              # ask your own; follow-ups keep context
python scripts/run_demo.py --ask "..."         # one-shot
python scripts/run_demo.py --reader extractive # no LLM in the loop
python -m nexus20.web --port 8768              # browser UI over the same data
```

```
[demo] 26 entities, 33 facts, 7 relations
[demo] embeddings=GeminiEmbeddings raw_dim=384 | reader=GeminiReader

  Where is Apple headquartered?                    -> Cupertino  (confidence=1.00)
  Who is the CEO of Microsoft?                     -> Satya Nadella  (confidence=1.00)
  Where is AAPL headquartered?                     -> Cupertino  (confidence=1.00)     # alias -> EID
  Apple headquartered_in located_in                -> clarify: California (1.14), United States (1.12)
  Microsoft ceo_of studied_at located_in           -> India  (confidence=1.00)         # 3-hop
  Apple ceo_of studied_at located_in located_in    -> clarify: United States (1.10), Alabama (1.09)   # 4-hop
  Lisa Chen works_at                               -> clarify: Stanford University (1.11), Nvidia (1.09)
  Who is the king of Atlantis?                     -> (abstained) [unknown_subject]
```

Rebuild after editing the corpus:

```powershell
python scripts/seed_demo.py --check      # rebuild + run the question set
python scripts/seed_demo.py --install    # make it the default store
```

The `--check` run scores two bars, because collapsing to a single answer is not always the right outcome here:

```
[seed] 6/9 collapsed to the exact answer; 9/9 had it in the returned candidate set.
```

Where the walk finds several candidates above threshold, the pipeline returns a `ClarificationRequest` listing them rather than guessing. `Lisa Chen works_at` returning *both* Nvidia and Stanford is the multi-valued design working, not a miss.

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
| **B+C (chat surface)** | `/api/chat/llm/stream` + Gemini/qwen `chat_composer` + neural-UI chat panel | Shipped 2026-05-06 |
| **B+C (sentence fallback)** | Pipeline `_sentence_fallback` — top-K cosine recovery when symbolic path returns Empty | Shipped 2026-05-06 |
| **B+C (SLM reader wiring)** | `Nexus20Adapter.query` SLM mode now calls `reader.answer` over walker-chain + top-K cosine neighbors. S5 SLM 50%→80.8% | Shipped 2026-05-06 |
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
| `NEXUS20_EMBED_PROVIDER` | `gemini` if a key is set, else `st` | `gemini` (hosted) or `st` (local sentence-transformer) |
| `NEXUS20_EMBED_DIM` | `384` | Gemini Matryoshka output dim; must equal `raw_dim` |
| `NEXUS20_READER` | `gemini` if a key is set, else `extractive` | `gemini`, `extractive`, or `none` |
| `NEXUS20_LLM_MODEL` | `gemini-2.5-flash-lite` | Gemini reader model |
| `GOOGLE_API_KEY` | — | Gemini key. `GEMINI_API_KEY` accepted as an alias. Read from `.env` if present. |

## Known limitations

- **Natural-language multi-hop over-walks.** The tree walker's floor of 100% on 3-hop and 4-hop holds for *explicit relation chains* (`Apple ceo_of studied_at located_in`). Given free-form natural language it can consume hops the question didn't ask for — "Where does Lisa Chen work?" may walk `works_at → ceo_of → born_in` and answer with a city. Overall S5 is 50.0% standalone for this reason, and 80.8% with a reader. The per-hop floors are the distinctive result; the parser is the weak link above them.
- **Ambiguous surface names block queries rather than resolving them.** Two entities sharing a name is handled correctly at the storage layer, but at query time the disambiguator returns a `ClarificationRequest` for *every* query touching that name. Correct behaviour, but it means a corpus with real homographs needs the caller to handle clarification turns. The shipped demo corpus keeps canonical names unique and demonstrates the ID indirection through aliases instead.
- **Highest latency of the five.** 320 ms – 10 s cold p95. The sequential walk with `beam=4, max_depth=4` is many more probes than a single unbind or a single cosine-NN. This is the price of standalone multi-hop.
- **Multi-turn is the weakest suite** (S6 29.4%), unchanged by the encoder swap. `EpisodeBuffer` handles pronouns and type-filtered references, but the numbers say there's substantial headroom.
- **No durable persistence beyond the JSON snapshot.** The HRR store is rebuilt from `store.json` at startup; there is no incremental write-ahead path outside the opt-in `EventLog`.
- **S5 negation is the hardest case** — 50% standalone and 50% with a reader, the one sub-suite a reader does not improve.

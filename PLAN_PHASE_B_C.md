# NEXUS-20 — Phase B + C Build Plan

**Status**: draft, 2026-05-06
**Author**: Brad / Claude (Opus 4.7)
**Predecessor**: `PLAN.md` (Phase 0+A — shipped). See also `C:\Users\compsmart\.claude\plans\rosy-waddling-quilt.md`.
**Goal**: close the gap to mem0 / Letta / Zep on the dimensions where they currently win (free-text ingest, multi-turn, temporal, conflict, deployability) without giving up nexus-20's structural advantages (standalone multi-hop, set-valued probe, sub-30ms p95).

This document is the umbrella plan. Each workstream lists 2–3 candidate options so we can A/B them under `TEST_PLAN_PHASE_B_C.md` and pick the winner before merging.

---

## Anchors — current Phase A baseline (2026-05-05)

| Metric | n20 standalone | n20 SLM | Best other |
|---|---|---|---|
| S1 basic recall | 90.0% | 90.0% | 100% (n18, n19) |
| S2 paraphrase | 75.8% | 75.8% | 93.3% (n18) |
| S3 aliases | **45.5%** | 54.5% | 81.8% (n18) |
| S4 relation synonyms | 70.0% | 70.0% | 80.0% (n18) |
| S5 multi-hop | **50.0%** | 42.3% | 23.1% (n18) ← *we lead* |
| S5 3-hop / 4-hop | **100% / 100%** | — | 0% (everyone else) |
| S6 multi-turn | **29.4%** | 29.4% | 64.7% (n18) |
| S7 N=1000 EM | 93.3% | — | 100% (n18, n19) |
| S7 N=1000 p95 | **~29 ms** (post-fix) | — | 1.2 ms (n18) |
| S8 final EM | 100% | — | 100% |

**Targets after Phase B+C:**

| Metric | Floor (must not regress) | Target |
|---|---|---|
| S1 | ≥ 90% | ≥ 95% |
| S2 | ≥ 75% | ≥ 85% |
| S3 | ≥ 45% | ≥ 75% |
| S4 | ≥ 70% | ≥ 80% |
| S5 (overall) | ≥ 50% | ≥ 60% |
| S5 3/4-hop | 100% | 100% (must hold) |
| S6 multi-turn | ≥ 29% | ≥ 60% |
| S7 N=1000 p95 | ≤ 50 ms | ≤ 50 ms |
| S9 temporal (new) | n/a | ≥ 70% |
| S10 conflict (new) | n/a | ≥ 70% |
| S11 episode (new) | n/a | ≥ 60% |

---

## Workstream map

| W | Title | Phase | Primary win | Risk |
|---|---|---|---|---|
| **W1** | SLM-driven extractor (replace Gemini) | B | free, no quota, free-text ingest, S3/S4 lift | extraction quality vs Gemini 2.5 Flash Lite |
| **W2** | Realtime chat ingest in web UI | B | live demo + dogfooding | UX, latency budget |
| **W3** | Conversation / episodic layer | B | S6 from 29% → 60%+ | scope creep, dialog state model |
| **W4** | Embedding swap (MiniLM → modern) | B | S2 / S3 lift, alias quality | dim/tokenizer changes ripple through HRR |
| **W5** | Temporal layer (event log + valid-time) | B | parity with Zep; S9 enabled | schema churn |
| **W6** | Conflict resolution + provenance | C | parity with Zep on supersede | requires W5 |
| **W7** | Salience / forgetting / compression | C | scaling beyond N=10k | premature without size pressure |
| **W8** | Letta-style memory tools | C | better agent UX | mostly packaging |
| **W9** | Procedural / preference memory | C | differentiator | needs lab spec |
| **W10** | MCP server packaging | C | usable by any instruct model | minor |

Sequencing: **W1 + W4 in parallel → W2 → W3 → W5 → W6 → W10 → (W7, W8, W9 opportunistic).**

---

## W1 — SLM-driven extractor

**Why**: `nexus20/extraction.py::GeminiExtractor` is correct but costs money and requires `GOOGLE_API_KEY`. Qwen3.6-35B-A3B already runs locally via Ollama (`bench/slm/qwen_backbone.py`) and is the SLM the bench is locked to. Reusing it for ingestion gives us a single free SLM substrate for both reading and writing, removes the Google dependency, and unblocks W2.

**Where it lives**: new module `nexus20/extraction_slm.py` next to `extraction.py`. Old Gemini path stays as a fallback (env-selectable) so we can compare quality side-by-side.

**Reference points already in place**:
- `bench/slm/qwen_backbone.py::generate()` — deterministic, JSON-prompt friendly, 4k ctx.
- `nexus20/canonicalizer.py::CANONICAL_RELATIONS` + `build_constrained_extraction_prompt` — already produces a vocab-constrained prompt that any instruct model can follow.
- `nexus20/extraction.py::_parse_json_triples` — robust JSON-array decoder; reusable.

### Design

```
SlmExtractor.extract(text, domain, source) -> list[ExtractedTriple]
  ├─ pass 1: build_constrained_extraction_prompt(CANONICAL_RELATIONS).format(text=text)
  │            → qwen_backbone.generate(prompt, max_new_tokens=2048, system=EXTRACT_SYSTEM)
  │            → _parse_json_triples()
  ├─ pass 2: build_constrained_enrichment_prompt(CANONICAL_RELATIONS).format(text=text, existing=...)
  │            → same path
  └─ dedup + min_confidence filter (existing helper)
```

A streaming variant `extract_stream()` mirrors the Gemini one for the SSE preview endpoint — Ollama's `/api/generate` supports `stream: true`.

### Options to A/B

| Option | What | Hypothesis |
|---|---|---|
| **A1**: 2-pass, constrained prompt, qwen36-text | Same prompts as Gemini | Free, 80–95% of Gemini's recall |
| **A2**: 1-pass, constrained prompt | Fold pass-2 enrichment into pass 1 | Faster, slightly lower recall — pick if pass-2 yield is < 20% over pass-1 |
| **A3**: 2-pass + chain-of-thought relation grounding | Ask the SLM to first list candidate predicates from `CANONICAL_RELATIONS` for each sentence, then emit triples | Better S4 alignment; slower |
| **A4**: structured-output mode (Ollama JSON schema) | Use Ollama's `format=json` with the constrained-relation enum | Cleaner parsing; depends on Ollama version |

Acceptance: A* must reach ≥ 90% of Gemini's triple-yield on the same 50-document fixture (counted by exact (s,r,o) match) AND ≤ 2× Gemini's wall-clock per document.

### Concrete edits

1. New `nexus20/extraction_slm.py` with `SlmExtractor` class, same public surface as `GeminiExtractor` (`extract`, `extract_stream`, takes `model_id` + `host` from env).
2. `nexus20/web.py::WebState._extractor` — switch to factory: `BENCH_EXTRACTOR=slm` (default) | `gemini`. Reuses the `_extractor` cache.
3. `nexus20/extraction.py` — leave as-is (don't touch the working path until W1 lands).
4. Bench shim: `bench/adapters/nexus20_adapter.py` gains an optional ingestion-time hook so S7/S8 can ingest *raw text* through the extractor (currently they inject triples directly — that's why we never see extraction quality in the leaderboard).

---

## W2 — Realtime chat ingest

**Why**: today the web UI has separate "ask a question" and "paste text → ingest" panels. The mem0/Letta/Zep mental model is "talk to it, it remembers." Wiring the extractor into the chat flow makes nexus-20 feel like those tools without changing the substrate.

**Where it lives**: `nexus20/web.py` + `nexus20/web_static/index.html`.

### Design

New endpoint `POST /api/chat` with payload `{message, session_id, mode}`:

```
mode = "ingest"   → run extractor on `message`, commit triples, return {extracted: N, triples: [...]}
mode = "ask"      → existing query path
mode = "auto"     → SLM intent classifier decides: question vs statement
                    → if statement: ingest_then_acknowledge
                    → if question:  query (with episode context, see W3)
                    → returns {kind, ...}
```

The classifier is a single qwen call with a 1-line system prompt; treat it as cheap (< 100 ms with the model already loaded).

### Options to A/B

| Option | Classifier | Latency budget |
|---|---|---|
| **B1**: rule-based (ends in `?` or starts with `who/what/when/where/why/how/is/are/does/do/can/could/will/would`) | regex | ~0 ms |
| **B2**: SLM zero-shot intent classifier | qwen single call | 50–150 ms |
| **B3**: hybrid — rule first, SLM only when ambiguous | both | ~10 ms typical |

B3 is the expected winner. Test plan compares accuracy on a 100-utterance hand-labelled fixture.

### Concrete edits

1. `web.py` — add `chat()` method on `WebState`, `/api/chat` route on the handler.
2. `web_static/index.html` — convert the existing query box into a chat transcript with role bubbles. The extractor's "preview before commit" UX moves to a *toggle* (paranoid mode) rather than a separate page.
3. `WebState` gains a `Dict[session_id, EpisodeBuffer]` (see W3) keyed by browser-session UUID.

---

## W3 — Conversation / episodic layer

**Why**: S6 is our worst suite (29%). The pipeline already has a `ConversationContext` skeleton (`nexus20/pipeline.py:39`) but it only carries `previous_subject_eid` + `previous_answer`. mem0/Letta succeed here because they keep richer dialog state and resolve anaphora before retrieval.

### Design

Two-tier memory:
- **Episodic buffer** (per session): last K turns, each with `(turn_idx, user_text, resolved_intent, answer, focus_eids[])`. Bounded; oldest evicted or summarised.
- **Semantic store** (existing HRR): facts that have crossed an "is this a durable fact" gate (W7 will weight this).

Anaphora resolution path:
```
intent = parser.parse(user_text)
if intent.subject_phrase is empty or matches PRONOUN regex:
    candidate_eids = episode.focus_stack[-3:]      # most-recent-first
    resolved_eid  = best_match(intent, candidates)  # type-compatible with parser-suggested relations
    intent.subject_phrase = table.label(resolved_eid)
```

### Options to A/B

| Option | What | Hypothesis |
|---|---|---|
| **C1**: rule-based focus stack (push subject + answer each turn, pronoun → top of stack matching type) | no LLM | solves ~70% of S6 context-dependent turns |
| **C2**: SLM-rewrite ("given conversation: …, rewrite the latest turn as a self-contained question") | qwen call per turn | higher quality, 100–300 ms latency |
| **C3**: hybrid — C1 first, fall back to C2 only when type-match fails or top-K candidates tie | best of both | expected best |

### Concrete edits

1. New `nexus20/episode.py` with `EpisodeBuffer` dataclass.
2. `pipeline.py` — extend `Nexus20Pipeline.ask(question, *, episode=None)` to accept the buffer; existing call sites pass `None` and behaviour is unchanged.
3. `bench/adapters/nexus20_adapter.py` — S6 currently sends each turn through fresh `ask()` calls; add a per-dialog `EpisodeBuffer` keyed by dialog id.
4. `web.py::WebState.chat()` (W2) constructs/threads `EpisodeBuffer` per session.

---

## W4 — Embedding swap (MiniLM → modern)

**Why**: `nexus20/encoder.py` defaults to `sentence-transformers/all-MiniLM-L6-v2` (2020, 384-dim). S2/S3 paraphrase + alias scores are below where they should be. The HRR substrate is dim-agnostic via the random projection (`raw_dim` → `output_dim=2048`), so swapping the underlying encoder is a one-line change *if* we re-fit the ZCA and re-encode the corpus.

### Constraints

- Output dim of HRR vectors is fixed at 2048 (the `_projection` matrix). The encoder's raw dim can change; only `raw_dim` and the projection seed need to update.
- Whitening (`fit()`) must be redone with the new model on a representative corpus. Save fitted state to `nexus_checkpoint/encoder_proj.pt` so subsequent loads skip the fit.
- The `symbol()` HRR-unitary path is independent of the encoder choice — it just needs deterministic vectors.

### Options to A/B

| Option | Model | Raw dim | Notes |
|---|---|---|---|
| **D1** (baseline) | `all-MiniLM-L6-v2` | 384 | current; control |
| **D2** | `BAAI/bge-small-en-v1.5` | 384 | strong English retrieval, MIT |
| **D3** | `intfloat/e5-small-v2` | 384 | needs `query: ` / `passage: ` prefix; affects router logic |
| **D4** | `nomic-ai/nomic-embed-text-v1.5` | 768 | dimensional bump; matryoshka — can truncate to 384 |
| **D5** | `BAAI/bge-base-en-v1.5` | 768 | larger, slower, often best EM |
| **D6** | `Snowflake/snowflake-arctic-embed-s` | 384 | recent, strong on alias/synonym |

Acceptance: each candidate must beat MiniLM by ≥ 5 pp on S2 *and* S3 simultaneously without regressing S1 or S5 by more than 2 pp. Latency p95 increase ≤ 1.5×.

### Concrete edits

1. `encoder.py::TextEncoder` — make `model_name` and `raw_dim` env-driven (`NEXUS20_EMBED_MODEL`, default to current). Keep the `_projection` seeded by `seed=20` so the HRR space is deterministic.
2. Add `scripts/refit_encoder.py` — load entity+relation+fact text, refit ZCA, write to `nexus_checkpoint/`.
3. `requirements.txt` — pin one or more candidates as optional extras.
4. The `_disambig` pipeline cache invalidates on entity-table size; need a *separate* cache invalidation when the encoder model changes (rare, but include a model-name check).

---

## W5 — Temporal layer (Phase B core)

**Why**: this is the headline Phase B item from the predecessor plan. Without it, nexus-20 cannot answer "what was true when" or supersede facts cleanly. Zep's main differentiator.

### Design

Append-only event log + current-state HRR view:

```
events.jsonl              # one event per line
  {"event_id": "ev_000123",
   "ts": "2026-05-06T14:22:01Z",         # transaction time
   "valid_from": "2024-01-15", "valid_to": null,    # bi-temporal validity
   "op": "assert",                        # assert | retract | supersede
   "fact": {"subject": "ent_0042", "relation": "ceo_of", "object": "ent_0099"},
   "supersedes": null,                    # event_id of fact this overrides
   "provenance": {"source": "wikipedia:Apple_Inc.", "extractor": "slm-qwen36", "confidence": 0.91}}
```

The HRR store is reconstructed from the *current view* (events with `valid_to is null` and not superseded). Time-aware queries pass a timestamp into the walker; the walker re-projects the current view at that timestamp before probing.

### Options to A/B

| Option | What | Cost |
|---|---|---|
| **E1**: full bi-temporal (valid + transaction time) | maximum power, matches Zep | larger event size, more code |
| **E2**: valid-time only (assert / retract on a single timeline) | simpler, covers ~80% of use cases | can't answer "what did we know on day D" |
| **E3**: snapshot every N events + delta replay | fast time-travel queries | engineering complexity |

E1 is correct for parity with Zep; E2 is correct as a first cut to unblock W6. Recommendation: ship **E2 first, plan migration path to E1**.

### Concrete edits

1. New `nexus20/events.py` with `EventLog` (append-only) + `current_view(ts) -> list[Fact]`.
2. `hrr_store.HRRStore.build(facts)` already accepts a fact list — `current_view()` returns one.
3. `pipeline.py::ask(question, *, as_of=None)` — when `as_of` set, rebuild the store from `current_view(as_of)` (cached by timestamp).
4. New bench suite **S9 temporal** (datasets/S9_temporal.json) — 30 questions over a corpus with valid-time changes.

---

## W6 — Conflict resolution + provenance (Phase C core)

**Why**: with W5 in place, "Bob worked at X" → "Bob works at Y" can be modelled as `supersede`. Provenance lets the answer carry "according to Wikipedia/this chat/this URL".

### Design

- Ingestion-time conflict detector: when `(subject, relation)` already has a value and the relation is functional (cardinality=1 in `RelationSchema`), emit a `supersede` event rather than a fresh `assert`.
- `Answer` dataclass already has a `Provenance` slot (`schema.py`); thread it through the walker and into the SLM reader.
- New endpoint `GET /api/facts/{id}/history` for the UI.

### Options to A/B

| Option | Conflict policy | Notes |
|---|---|---|
| **F1**: latest-write-wins | simplest; dangerous if extractor is noisy | |
| **F2**: confidence-weighted (keep existing if its confidence ≥ new) | rejects low-quality overrides | |
| **F3**: source-preference list (curated source > LLM extraction > chat) | reflects ground truth hierarchy | requires source taxonomy |

Recommend F2 as default + F3 as opt-in. Test on a hand-built S10 dataset with intentional contradictions.

---

## W7 — Salience / forgetting / compression

**Why**: without an eviction policy, the store grows unbounded. mem0/Letta both have strategies (Letta: recall→archival promotion; mem0: LLM-driven UPDATE/DELETE). Premature without scale pressure, but the hooks should land in W5 so we don't have to retrofit later.

### Options to A/B

| Option | What | Trigger |
|---|---|---|
| **G1**: usage-counter eviction (LRU on (subject, relation)) | simple | `n_facts > N_max` |
| **G2**: SLM compaction — periodically ask qwen "summarise these 10 episode turns into 1 fact" | rich | nightly cron |
| **G3**: importance score from extraction (`ExtractedTriple.confidence` × source weight) — drop bottom 1% | passive | every ingest |

Don't ship in B+C — note hooks only.

---

## W8 — Letta-style memory tools

**Why**: Letta exposes memory operations as agent tools. We have everything in `WebState` already (`add_entity`, `add_fact`, `delete_fact`, `patch_fact`, `delete_entity`). Wrapping them as MCP tools (W10) covers most of this for free; the remaining piece is exposing them with friendly Letta-style names.

Defer to W10 — the tool surface ships there.

---

## W9 — Procedural / preference memory

**Why**: differentiator vs all three competitors. "User prefers concise answers" is a different category from "Apple is in Cupertino". Don't share a vector space — use a separate namespace.

### Design (sketch only — needs lab spec)

- New `EntityType.preference` and `Relation.preference_value`.
- Disambiguator skips this namespace at query time unless intent is preference-typed.
- Procedural memories carry a *strength* score that increments on reuse and decays on contradiction.

Status: **blocked on lab directive**; document only.

---

## W10 — MCP server packaging

**Why**: makes nexus-20 callable from Claude, GPT, any MCP-aware client. Right now it's only reachable via its private HTTP API.

**Where it lives**: new package `nexus20-mcp/` (sibling of `nexus20/`) with a single `server.py`.

### Tools to expose

| MCP tool | Wraps | Letta-equivalent |
|---|---|---|
| `memory.ingest_text(text, source?, domain?)` | `WebState.ingest_text` | `core_memory_append` |
| `memory.ingest_url(url)` | `WebState.ingest_url` | — |
| `memory.ask(question, as_of?, session_id?)` | `WebState.query_with_trace` | `recall_memory_search` |
| `memory.list_entities(filter?)` | `WebState.entities` | `core_memory_get` |
| `memory.list_facts(subject?, relation?)` | `WebState.facts` | — |
| `memory.add_fact(subject, relation, object)` | `WebState.add_fact` | `core_memory_replace` |
| `memory.update_fact(fact_id, …)` | `WebState.patch_fact` | `core_memory_replace` |
| `memory.forget_fact(fact_id)` | `WebState.delete_fact` | `core_memory_remove` |
| `memory.history(subject, relation)` | `EventLog.history()` (W6) | — |
| `memory.set_preference(key, value)` | W9 | — |

### Options to A/B

| Option | Transport | Notes |
|---|---|---|
| **H1**: stdio MCP (Python `mcp` SDK) | stdio | works with Claude Code, Claude Desktop, any local client |
| **H2**: SSE / HTTP MCP | HTTP | works with hosted/web clients |
| **H3**: both, behind a unified server | stdio + HTTP | extra surface; recommended |

Recommend **H3** — minimal incremental code beyond H1.

### Concrete edits

1. New module `nexus20_mcp/server.py` using the official `mcp` Python SDK.
2. New entry in `nexus-20/requirements.txt`: `mcp>=1.0`.
3. Tool input schemas mirror existing JSON payloads.
4. `README.md` adds an "MCP" section with claude_desktop_config.json snippet.

---

## Dependencies graph

```
W1 ─┬─→ W2 ─→ W3 ──┬─→ W5 ─→ W6 ─→ W10
W4 ─┘             │
                  └─→ S6 lift (independent verification)
W7 / W8 / W9 — opportunistic, after W6
```

Practical PR order: W1 → W4 → W2 → W3 → W5 → W6 → W10. Each PR carries its own A/B numbers from `TEST_PLAN_PHASE_B_C.md`.

---

## Open questions / risks

- **Qwen extraction quality**: unknown until W1 fixture run. If yield < 80% of Gemini, fall back to Gemini-as-default and qwen-as-opt-in.
- **Embedding swap blast radius**: re-fitting ZCA invalidates `nexus_checkpoint/`. Need a versioned checkpoint format.
- **Bi-temporal vs valid-time**: shipping E2 first means a migration path later. Document the migration up-front so we don't paint ourselves into a corner.
- **MCP standard volatility**: `mcp` Python SDK is still iterating; pin the version and revisit.
- **Bench-suite leakage**: when we add S9/S10/S11, the fairness contract (`docs/methodology/fairness-contract.md`) must be updated so we don't accidentally regress n16–n19 on those suites for a stale reason.

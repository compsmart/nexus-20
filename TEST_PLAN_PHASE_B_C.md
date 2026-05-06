# NEXUS-20 — Phase B+C Test Plan

**Status**: draft, 2026-05-06
**Companion to**: `PLAN_PHASE_B_C.md`
**Goal**: every change in Phase B+C lands with a *before-and-after* number on the same fixture, and a clear pass/fail rule. No "this should be better" merges.

---

## 0. Operating principles

1. **Lock the baseline first.** Before any code change, capture the current bench numbers in `results/baseline_2026-05-06.json` and treat them as immutable.
2. **One workstream per A/B run.** Don't change two things at once — we'll never know which one moved the needle.
3. **Each option in the plan gets a row in a comparison table.** Pick the winner by a published rubric, then merge only that.
4. **Regression gates are absolute floors, not preferences.** Any merge that drops S5 3-hop below 100% is rejected, full stop — that is our single most defensible result.
5. **Fairness contract still applies.** No bench-specific shortcuts, no alias leakage from dataset files. New suites authored in `bench/datasets/` follow the same rules.

---

## 1. Baseline lock

**Owner**: first task before any W* work.

```powershell
cd D:\ai\agents\nexus-bench

# Standalone — full suite
python -m bench.runner --systems n16,n17,n18,n19,n20 `
    --suites s1,s2,s3,s4,s5,s6,s7,s8 --mode standalone

# SLM — n20 only (others already locked)
$env:BENCH_SLM_BACKEND="qwen"
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6 --mode slm

# Snapshot
python -m bench.report
Copy-Item results/report.md results/baseline_2026-05-06.md
```

Numbers to record (per system × suite × mode): `EM`, `latency_p95_ms`, `peak_rss_mb`, `subgroup_breakdowns` (S5 hop-depth, S6 turn-type).

---

## 2. Per-workstream A/B harness

Generic protocol applied to every workstream below:

```
1. Branch  : phase-bc-W{N}-{slug}
2. Run     : bench against the BASELINE first (re-run, sanity check it matches §1)
3. Implement option A
4. Run     : full bench, capture numbers
5. Implement option B (separate commit)
6. Run     : full bench
7. (option C if defined) — repeat
8. Decision: see per-W rubric. Merge winning option only.
9. Lock    : results/postW{N}_{date}.md becomes the new baseline for downstream W's.
```

All options run on the **same machine, same Ollama model, same bench seed** — record the env in the result file header.

---

## 3. W1 — SLM extractor (Gemini → qwen)

### Pre-existing baseline to beat

Gemini 2.5 Flash Lite, 2-pass, on a fixture of 50 paragraphs covering: people, companies, places, events, mixed-modality (Wikipedia article, news article, biography, story, FAQ).

**Capture from one Gemini run** (do this *before* swapping):
- `gemini_baseline.json`: per-paragraph `triples_extracted`, exact (s,r,o) set, mean confidence, wall-clock ms.

### A/B options (from W1)

| Option | Model | Passes | Format |
|---|---|---|---|
| **A0** | Gemini 2.5 Flash Lite | 2 | free-form JSON | (control)
| **A1** | qwen36-text | 2 | constrained-vocab prompt |
| **A2** | qwen36-text | 1 | constrained-vocab prompt |
| **A3** | qwen36-text | 2 | CoT pre-grounding |
| **A4** | qwen36-text | 2 | Ollama `format=json` |

### Metrics (per option, per paragraph)

| Metric | How |
|---|---|
| **Recall** | `\| extracted ∩ gold \| / \| gold \|` against a 50-paragraph hand-labelled gold set |
| **Precision** | `\| extracted ∩ gold \| / \| extracted \|` |
| **F1** | harmonic mean |
| **Yield-vs-A0** | `\| extracted \| / \| A0_extracted \|` |
| **Wall-clock per paragraph** | ms |
| **Triple noise** | % of triples where relation ∉ canonical vocab |

### End-to-end metric

After running each option's extractor on the **S7 N=1000 corpus as raw text**, re-run S7 standalone:

| Option | S7 N=1000 EM | S7 p95 ms | S5 multi-hop EM |
|---|---|---|---|
| A0 (gemini) | (record) | (record) | (record) |
| A1 | … | | |
| A2 | … | | |
| A3 | … | | |
| A4 | … | | |

### Pass/fail rubric

- **Recall ≥ 0.90 × A0** AND **F1 ≥ 0.85 × A0** AND **wall-clock ≤ 2× A0** → option is acceptable.
- Of acceptable options: pick highest end-to-end S5+S7 average.
- If *no* qwen option passes, mark Gemini as default and ship qwen as `BENCH_EXTRACTOR=slm` opt-in. (Don't block W2 — chat ingest still works on Gemini.)

### Regression gates

- S1, S2 standalone must not regress vs §1 baseline by > 1 pp (the extractor doesn't touch retrieval — any regression is an integration bug).

---

## 4. W2 — Realtime chat ingest

### Components to test

1. Intent classifier accuracy (rule / SLM / hybrid).
2. End-to-end "talk to it" flow.
3. Roundtrip latency budget.

### Intent classifier

**Fixture**: `tests/data/chat_intent_100.jsonl` — 100 utterances hand-labelled `ingest` | `ask` | `command` (e.g., "forget that", "show me everything about X").

| Option | Accuracy | Latency p50 |
|---|---|---|
| B1 rule | (record) | (record) |
| B2 SLM | | |
| B3 hybrid | | |

Pass: hybrid B3 ≥ 95% AND latency p50 ≤ 50 ms. If B1 alone hits 95%, ship B1.

### End-to-end test

`tests/test_chat_ingest.py`:

```
session = new_session()
chat("Alice works at Acme.")             → ingest, expect 1 triple
chat("Where does she work?")              → ask, expect "Acme"
chat("Actually she moved to Beta Corp.")  → ingest with conflict (W6 path; pre-W6 just appends)
chat("Where does Alice work?")            → ask, expect "Beta Corp" (post-W6) or AnswerSet (pre-W6)
```

This test gates the W2 merge. The conflict assertion is parameterised on whether W6 has landed.

### Latency budget

End-to-end (chat-in → chat-out) p95:

| Path | Target |
|---|---|
| ask (no SLM read) | ≤ 100 ms |
| ask (SLM read) | ≤ 1500 ms |
| ingest (single sentence) | ≤ 2000 ms |
| ingest (paragraph) | ≤ 6000 ms |

---

## 5. W3 — Conversation / episodic layer

### Bench

S6 multi-turn — currently 29.4% standalone. Split breakdown matters:
- *Independent turns*: 66.7% (don't break this)
- *Context-dependent turns*: 9.1% (this is what we're lifting)

| Option | S6 mean EM | S6 indep | S6 context-dep | Wall-clock per turn |
|---|---|---|---|---|
| (baseline, no episode buffer) | 29.4% | 66.7% | 9.1% | ~30 ms |
| C1 rule focus stack | | | | |
| C2 SLM rewrite | | | | |
| C3 hybrid | | | | |

### Pass/fail

- **C* must lift S6 mean ≥ 50%** AND **context-dep ≥ 40%** AND **independent must not drop below 60%**.
- If C1 alone hits the bar, ship C1 (cheaper, no SLM dependency).
- If only C3 hits the bar, accept the latency cost (it's only on context-dependent turns).

### Regression gates

- S1 / S2 must not move (episode buffer must be inert when no prior turn exists).
- S5 multi-hop must not regress — if the buffer is leaking subjects into single-turn queries, that's a bug.

---

## 6. W4 — Embedding swap

### Bench

Each candidate runs the **full 8-suite standalone** with a fresh-fitted ZCA. Compute hits S2/S3 hardest; S1 / S5 / S7 should be near-flat or up.

| Option | S1 | S2 | S3 | S4 | S5 | S6 | S7 N=1000 EM | S7 N=1000 p95 |
|---|---|---|---|---|---|---|---|---|
| D1 MiniLM (control) | 90 | 75.8 | 45.5 | 70 | 50 | 29.4 | 93.3 | 29 ms |
| D2 bge-small | | | | | | | | |
| D3 e5-small-v2 | | | | | | | | |
| D4 nomic-embed-text-v1.5 | | | | | | | | |
| D5 bge-base | | | | | | | | |
| D6 arctic-embed-s | | | | | | | | |

### Pass/fail rubric

A candidate wins if **all** of:

1. S2 ≥ 80% **AND** S3 ≥ 60% (the lift we're paying for).
2. S1 ≥ 88%, S4 ≥ 68%, S5 ≥ 48% (no meaningful regression).
3. **S5 3-hop and 4-hop both at 100%** — non-negotiable.
4. S7 N=1000 p95 ≤ 50 ms (we have headroom from 29 ms; absorb up to 1.5×).
5. Peak RSS ≤ 2× baseline (D5 will likely fail this — accept it only if the EM lift is dramatic).

### Tiebreak

If two candidates pass: pick the smaller one (operational simplicity), then the more permissively-licensed one.

### Special test

**ZCA stability check**: re-fit on three different corpora (S1 entities, S7 N=1000 entities, web-ingested mixed corpus). The principal whitening directions should be stable — if cosine of the top-10 ZCA eigenvectors changes by > 0.3 between fits, the random-projection seed needs revisiting.

---

## 7. W5 — Temporal layer (S9 new)

### New bench suite: S9 temporal

`bench/datasets/S9_temporal.json` — 30 questions over a corpus where:
- 5 facts have a single `valid_from / valid_to` window.
- 5 facts have no end (still current).
- 5 facts are superseded mid-corpus.
- 5 questions ask "as of <date>".
- 5 questions ask "currently".
- 5 questions ask "when did <event>".

Author the dataset *before* implementing E* so it isn't shaped to the implementation.

| Option | S9 EM | S9 by question type |
|---|---|---|
| (no temporal) | 0% | trivially fails |
| E1 bi-temporal | | |
| E2 valid-time only | | |
| E3 snapshot+delta | | |

### Pass/fail

- E*: S9 ≥ 70% AND no regression on S1–S8 by > 1 pp (the temporal layer must be inert when `as_of` is None).
- Latency: queries with `as_of=None` (the common path) must not regress.
- Queries with `as_of=<date>`: p95 ≤ 200 ms (rebuild + probe).

---

## 8. W6 — Conflict resolution + provenance (S10 new)

### New bench suite: S10 conflict

`bench/datasets/S10_conflict.json` — 20 question/answer pairs over a corpus with intentional contradictions:
- 5 latest-wins cases ("X works at A" → later "X works at B" → ask "where does X work?").
- 5 confidence-aware cases (low-conf supersede attempt should be rejected).
- 5 source-priority cases (Wikipedia overrides chat).
- 5 abstain cases (genuinely contradictory with no policy resolution).

| Option | S10 EM | False supersede rate |
|---|---|---|
| F1 latest-wins | | |
| F2 confidence-weighted | | |
| F3 source-preference | | |

### Pass/fail

- F2 default: S10 ≥ 70%, false-supersede rate ≤ 10%.
- Provenance test: every answer carries a non-empty `Provenance` block. Spot-check 20 answers manually for honesty.

### Regression gates

- S5 abstain (already 100%) must hold — conflict resolution must not turn into hallucination.

---

## 9. W7 / W8 / W9

W7 (forgetting) and W9 (procedural) are deferred — note hooks only, no test plan in this round.

W8 (Letta tools) ships inside W10 — its tests are W10's MCP integration tests.

---

## 10. W10 — MCP server

### Tests

`nexus20_mcp/tests/test_mcp_server.py`:

1. **Startup** — server boots over stdio, lists all 10 tools without error.
2. **Tool roundtrip** — each tool invoked with valid input returns valid JSON matching its declared schema.
3. **Schema validation** — invalid input returns a 400-equivalent error, not a stack trace.
4. **End-to-end via Claude Desktop** — manual: configure `claude_desktop_config.json`, run a 5-turn conversation that ingests, queries, lists facts, retracts, queries again. Capture transcript in `docs/mcp_smoke_2026-XX-XX.md`.
5. **HTTP transport parity** — every stdio test passes against the HTTP transport.

### Pass/fail

- All 10 tools roundtrip green.
- Manual smoke transcript shows the assistant correctly using `memory.ask` after `memory.ingest_text`.
- Latency parity: MCP-tool call → JSON response p95 ≤ 1.2× direct Python API call.

---

## 11. End-to-end smoke (post-merge of all W*)

`tests/test_e2e_phase_bc.py`:

```python
def test_e2e_chat_ingest_query_supersede_temporal():
    state = fresh_state()
    chat(state, "Alice works at Acme.", session="s1")
    chat(state, "Bob is Alice's manager.", session="s1")

    assert chat(state, "Where does Alice work?", session="s1") == "Acme"
    assert chat(state, "Who's her manager?", session="s1") == "Bob"   # anaphora — W3

    chat(state, "Alice moved to Beta Corp last month.", session="s1")
    assert chat(state, "Where does she work now?", session="s1") == "Beta Corp"  # W6
    assert chat(state, "Where did she work in January?", session="s1") == "Acme"  # W5

    facts = list_facts(state, subject="Alice")
    assert any(f["relation"] == "works_at" and f["object"] == "Beta Corp" and f["valid_to"] is None for f in facts)
    assert any(f["relation"] == "works_at" and f["object"] == "Acme" and f["valid_to"] is not None for f in facts)
```

This is the user-facing assertion: did we actually build a memory system that behaves like one?

---

## 12. Final regression check before any release

Before publishing any updated leaderboard:

```powershell
python -m bench.runner --systems n16,n17,n18,n19,n20 --suites s1,s2,s3,s4,s5,s6,s7,s8,s9,s10 --mode standalone
python -m bench.runner --systems n20 --suites s1,s2,s3,s4,s5,s6 --mode slm
python -m bench.report
```

Compare against `results/baseline_2026-05-06.md`. The release table must show:

- n16, n17, n18, n19 numbers unchanged on S1–S8 (no fairness drift).
- n20 floors hold (see PLAN §"Targets after Phase B+C").
- S9, S10 rows present for n20; n16–n19 expected to be 0 unless they are extended (out of scope here).

---

## 13. Result files (proposed structure)

```
results/
  baseline_2026-05-06.json         # locked
  W1_extractor_compare.json        # per-option scores from W1
  W3_episode_compare.json
  W4_embedding_compare.json
  W5_temporal_compare.json
  W6_conflict_compare.json
  W10_mcp_smoke_2026-XX-XX.md      # manual transcript
  release_2026-XX-XX.md            # final report
```

Each per-W file: header with env (model, host, commit, date), then a table of options × metrics, then a one-paragraph "winner + why".

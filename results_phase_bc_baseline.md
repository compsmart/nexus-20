# Phase B+C — implementation regression check

**Date**: 2026-05-06
**Scope**: verify that the W1+W2+W3+W4+W5+W6+W10 code drops do not regress the 2026-05-05 baseline on the suites the existing bench *can* exercise without bench-side changes.

## What changed in the code

| W | What landed | Default behaviour |
|---|---|---|
| W1 | `nexus20/extraction_slm.py`, `nexus20/ollama_client.py` — qwen36 extractor | Used by web/MCP `chat`/`ingest_text` paths only. Bench never calls extractor. **Inert for bench.** |
| W3 | `nexus20/episode.py`, `pipeline.ask(..., episode=)` | `episode=None` keeps old behaviour. **Inert for bench** (S6 uses framed prompts, not episode threading). |
| W4 | `nexus20/encoder.py` env vars | Default model unchanged (MiniLM-L6-v2). **Inert without env override.** |
| W5 | `nexus20/events.py` EventLog | Only fires when `NEXUS20_TEMPORAL=1`. **Inert by default.** |
| W6 | `nexus20/conflict.py` ConflictPolicy | Only fires when `NEXUS20_TEMPORAL=1`. **Inert by default.** |
| W2 | `WebState.chat`, `/api/chat` | Web-only. **Bench never calls it.** |
| W10 | `nexus20_mcp/server.py` MCP | Separate process. **Inert for bench.** |

Pipeline-level edit: `pipeline.ask` now branches on `episode` before falling through to the legacy `conversation` path. When neither is supplied, the function reaches the same disambiguator code as before.

Expected: zero EM drift on n20 standalone S1–S8 vs the 2026-05-05 baseline.

## Bench results — n20 standalone

| Suite | Baseline (2026-05-05) | After W1–W10 (2026-05-06) | Δ |
|---|---|---|---|
| S1 basic recall | 0.85 | 0.85 | 0 |
| S5 multi-hop & reasoning | 0.5769 | 0.5769 | 0 |
| S5 — 2-hop chains | 33% | 33% | 0 |
| S5 — **3-hop chains** | **100%** | **100%** | 0 ← floor holds |
| S5 — **4-hop chains** | **100%** | **100%** | 0 ← floor holds |
| S5 — reasoning abstain | 100% | 100% | 0 |
| S5 — reasoning commonality | 100% | 100% | 0 |
| S5 — reasoning comparison | 33% | 33% | 0 |
| S5 — reasoning negation | 50% | 50% | 0 |
| S8 final EM | 1.0 | 1.0 | 0 |

Conclusion: **no regression**, all critical 100% floors hold.

## Live extractor smoke (W1)

```
$ python -c "from nexus20.extraction_slm import SlmExtractor; ..."
Extracted 4 triples in 14.4s (qwen36-text, passes=1, max_new_tokens=1024)
  (Alice Smith, located_at, Acme Corp) conf=0.95
  (Alice Smith, located_at, Boston) conf=0.90
  (Alice Smith, measured_as, 1985) conf=0.90
  (Alice Smith, is_part_of, Bob Jones) conf=0.85
```

Quality observation: canonical-vocab constraint pushes all relations into the
fixed set. Some mappings are coarse (`works_at` → `located_at`, `manager` →
`is_part_of`). This is a known property of the constrained-relation prompt and
matches the 2-pass Gemini path. Quantitative A/B vs Gemini lives in W1's
fixture run (`TEST_PLAN_PHASE_B_C.md` §3) and is not in scope for this drop.

## Unit tests

```
$ python -m pytest tests/ -q
31 passed, 1 skipped (live Ollama gate), 3 warnings
```

New test files:
- `tests/test_episode.py` — focus stack, pronoun typing, fallback (6 tests)
- `tests/test_events.py` — assert/supersede/retract/history/persistence (4 tests)
- `tests/test_conflict.py` — F2 policy across 6 scenarios (6 tests)
- `tests/test_mcp_server.py` — tool list + schema validation (2 tests)
- `tests/test_extraction_slm.py` — factory, fallback, live smoke (3 tests; 1 skipped)

Existing tests (`test_hrr_store_eids`, `test_ids`, `test_pipeline`,
`test_tree_walker`) all still pass.

## What's needed to actually move S6 / S9 / S10 numbers

1. **W3 needs a bench-adapter change.** S6 currently frames prior turns into
   the question text; the architectures are stateless across `query()` calls.
   To exercise the EpisodeBuffer, `Nexus20Adapter` needs to expose
   `start_dialog(did)` / `query_turn(did, q)` and `bench/suites/s6_multiturn.py`
   needs to call them. Once that lands the focus-stack lift should show up
   directly on `em_context_dependent`.
2. **W5/W6 need new suites.** S9 (temporal) and S10 (conflict) are described
   in `TEST_PLAN_PHASE_B_C.md` §7-8 but the dataset JSONs are not yet
   authored. Both should be written before implementation starts so the
   datasets aren't shaped to the code.
3. **W4 model bake-off** (`bench/datasets/`-only run with
   `NEXUS20_EMBED_MODEL=BAAI/bge-small-en-v1.5` etc.) needs `scripts/
   refit_encoder.py` to be run against each candidate to refresh ZCA. This
   is mechanical but each candidate is a ~5 minute fit + full bench pass.

These are the next three concrete units of work.

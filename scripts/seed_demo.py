"""Compile `nexus20/data/demo_corpus.json` into a loadable NEXUS-20 store.

Writes `demo_store.json` (facts over opaque EIDs) and `demo_table.json` (the
EntityTable: canonical names, types, aliases). Both are committed, so a fresh
clone is demo-ready; re-run this only after editing the corpus.

    python scripts/seed_demo.py                 # rebuild the demo store
    python scripts/seed_demo.py --check         # rebuild, then run the questions
    python scripts/seed_demo.py --install       # also make it the default store

Entities are keyed "Canonical|type" in the corpus, so two entities that share a
surface name still get separate EIDs -- which is the whole point of the
EntityTable indirection. Note that genuinely ambiguous surface names make every
query touching them return a ClarificationRequest, so the shipped corpus keeps
names unique and demonstrates the indirection via aliases instead.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nexus20.gemini_backend import load_env  # noqa: E402
from nexus20.ids import EntityTable  # noqa: E402

DATA_DIR = ROOT / "nexus20" / "data"
CORPUS_PATH = DATA_DIR / "demo_corpus.json"
DEMO_STORE = DATA_DIR / "demo_store.json"
DEMO_TABLE = DATA_DIR / "demo_table.json"
DEFAULT_STORE = DATA_DIR / "store.json"
DEFAULT_TABLE = DATA_DIR / "table.json"


def build() -> tuple[EntityTable, list[dict]]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))

    table = EntityTable()
    by_key: dict[str, str] = {}
    for spec in corpus["entities"]:
        eid = table.add(
            spec["canonical"],
            type=spec.get("type"),
            aliases=spec.get("aliases", []),
        )
        by_key[f"{spec['canonical']}|{spec.get('type')}"] = eid.eid

    rows: list[dict] = []
    for subject, relation, obj in corpus["facts"]:
        if subject not in by_key:
            raise SystemExit(f"unknown subject key in corpus: {subject!r}")
        # Objects may be an entity key ("Cupertino|city") or a bare literal.
        if obj in by_key:
            rows.append({
                "subject": by_key[subject],
                "relation": relation,
                "object": by_key[obj],
                "object_is_entity": True,
            })
        else:
            rows.append({
                "subject": by_key[subject],
                "relation": relation,
                "object": obj,
                "object_is_entity": False,
            })
    return table, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="run the corpus demo questions after building")
    ap.add_argument("--install", action="store_true",
                    help="also copy over store.json / table.json (the default store)")
    args = ap.parse_args()

    load_env()
    table, rows = build()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.save(DEMO_TABLE)
    DEMO_STORE.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[seed] {len(rows)} facts -> {DEMO_STORE.relative_to(ROOT)}")
    print(f"[seed] {len(table._records)} entities -> {DEMO_TABLE.relative_to(ROOT)}")

    if args.install:
        shutil.copyfile(DEMO_STORE, DEFAULT_STORE)
        shutil.copyfile(DEMO_TABLE, DEFAULT_TABLE)
        print(f"[seed] installed as the default store "
              f"({DEFAULT_STORE.name} / {DEFAULT_TABLE.name})")

    if not args.check:
        print("[seed] ready: python scripts/run_demo.py")
        return 0

    from nexus20.web import _load_state
    state = _load_state(
        DEMO_STORE, DEMO_TABLE,
        beam=6, max_depth=5, probe_threshold=0.15, abstain_threshold=0.0,
    )
    pipeline = state.pipeline
    encoder = state.store.encoder
    backend = type(encoder.embeddings).__name__ if encoder.embeddings else "sentence-transformers"
    print(f"[seed] embeddings={backend} | reader={type(pipeline.reader).__name__}\n")

    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    exact = covered = 0
    for case in corpus["demo_questions"]:
        result = pipeline.ask(case["q"])
        kind, got = _outcome(result)
        expect = case["expect"]
        expected = set() if expect is None else set(
            expect if isinstance(expect, list) else [expect]
        )
        # Two bars. EXACT is a collapsed answer equal to the expectation.
        # IN-SET means the pipeline declined to collapse and asked which of
        # several candidates you meant -- and the right answer is among them.
        # That is a designed outcome here, not a failure, so it is scored
        # separately rather than counted as a miss.
        if got == expected:
            mark, exact, covered = "EXACT ", exact + 1, covered + 1
        elif expected and expected <= got:
            mark, covered = "IN-SET", covered + 1
        else:
            mark = "MISS  "
        label = f"{case['hops']}-hop" if case["hops"] else "unknown"
        print(f"[{mark}] ({label}) {case['q']}")
        print(f"         expected={sorted(expected)}  got={sorted(got)}  [{kind}]")
        if case.get("note"):
            print(f"         note: {case['note']}")

    total = len(corpus["demo_questions"])
    print(f"\n[seed] {exact}/{total} collapsed to the exact answer; "
          f"{covered}/{total} had it in the returned candidate set.")
    return 0


def _outcome(result) -> tuple[str, set[str]]:
    """Normalise Answer | AnswerSet | ClarificationRequest | None.

    Returns (kind, value_set). A ClarificationRequest contributes its options:
    the pipeline found those candidates and is asking which one you meant.
    """
    if result is None:
        return "none", set()
    kind = type(result).__name__
    options = getattr(result, "options", None)
    if options is not None:
        return kind, {str(o["value"]) for o in options if o.get("value") is not None}
    values = getattr(result, "values", None)
    if values is not None:
        return kind, {str(v) for v in values if v is not None}
    value = getattr(result, "value", None)
    return kind, ({str(value)} if value is not None else set())


if __name__ == "__main__":
    raise SystemExit(main())

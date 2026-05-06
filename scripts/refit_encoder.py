"""Re-fit the TextEncoder ZCA on a representative corpus.

Usage:
    python -m scripts.refit_encoder --corpus data/store.json --out nexus_checkpoint/encoder_state.npz

Reads entity labels + relations + fact-sentences from the saved store,
re-fits ZCA whitening for the currently-selected encoder model, and writes
the fitted state to a .npz so subsequent loads skip the fit.

After swapping NEXUS20_EMBED_MODEL, run this once to refresh the whitening.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nexus20.encoder import TextEncoder  # noqa: E402


def collect_texts(store_path: Path, table_path: Path) -> list[str]:
    texts: list[str] = []
    if table_path.exists():
        rows = json.loads(table_path.read_text(encoding="utf-8"))
        # EntityTable.save format isn't strictly fixed; tolerate dict / list.
        if isinstance(rows, dict):
            entities = rows.get("entities", [])
        else:
            entities = rows
        for ent in entities:
            label = ent.get("canonical") or ent.get("label") or ""
            if label:
                texts.append(label)
            for a in ent.get("aliases", []) or []:
                if a:
                    texts.append(a)
    if store_path.exists():
        rows = json.loads(store_path.read_text(encoding="utf-8"))
        for r in rows:
            rel = r.get("relation", "")
            if rel:
                texts.append(rel.replace("_", " "))
            obj = r.get("object", "")
            if obj and not r.get("object_is_entity"):
                texts.append(str(obj))
    # de-dup, preserve order
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="refit_encoder")
    p.add_argument("--store", default="nexus20/data/store.json")
    p.add_argument("--table", default="nexus20/data/table.json")
    p.add_argument("--out",   default="nexus_checkpoint/encoder_state.npz")
    args = p.parse_args(argv)

    enc = TextEncoder()
    texts = collect_texts(Path(args.store), Path(args.table))
    if not texts:
        print("No texts found — refit aborted.", file=sys.stderr)
        return 2
    print(f"Refitting on {len(texts)} unique texts (model={enc.model_name}, raw_dim={enc.raw_dim})")
    enc.fit(texts)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        model=enc.model_name,
        raw_dim=enc.raw_dim,
        seed=enc.seed,
        mean=enc._mean,
        zca=enc._zca,
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""NEXUS-20 pre-loaded demo.

Loads the committed EntityTable + fact store (191 entities, 270 facts) and
answers questions through the full pipeline: intent parse -> disambiguate ->
tree walk -> collapse. Runs fully hosted on Gemini (embeddings + reader) when
GOOGLE_API_KEY is set, which is the intended web-server deployment.

    python scripts/run_demo.py                 # canned question set
    python scripts/run_demo.py --repl          # ask your own
    python scripts/run_demo.py --ask "..."     # one-shot
    python scripts/run_demo.py --reader extractive   # no LLM in the loop

For the browser UI over the same data: `python -m nexus20.web --port 8768`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nexus20.gemini_backend import load_env, make_reader  # noqa: E402
from nexus20.web import (  # noqa: E402
    DEFAULT_STORE_PATH,
    DEFAULT_TABLE_PATH,
    _load_state,
)

DEMO_QUESTIONS = [
    "Where is Apple headquartered?",
    "Who is the CEO of Microsoft?",
    "Where is AAPL headquartered?",              # alias -> EID
    "Apple headquartered_in located_in",         # 2-hop
    "Microsoft ceo_of studied_at located_in",    # 3-hop
    "Apple ceo_of studied_at located_in located_in",  # 4-hop
    "Lisa Chen works_at",                        # multi-valued
    "Who is the king of Atlantis?",              # abstains
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repl", action="store_true", help="interactive question loop")
    ap.add_argument("--ask", default=None, help="one-shot question")
    ap.add_argument("--reader", default=None,
                    help='"gemini" (hosted), "extractive", or "none"')
    ap.add_argument("--embedder", default=None,
                    help='"gemini" (hosted) or "st" (local sentence-transformer)')
    args = ap.parse_args()

    load_env()
    if args.embedder:
        os.environ["NEXUS20_EMBED_PROVIDER"] = args.embedder
    if args.reader:
        os.environ["NEXUS20_READER"] = args.reader

    state = _load_state(
        DEFAULT_STORE_PATH, DEFAULT_TABLE_PATH,
        beam=6, max_depth=5, probe_threshold=0.15, abstain_threshold=0.0,
    )
    pipeline = state.pipeline
    encoder = state.store.encoder
    backend = type(encoder.embeddings).__name__ if encoder.embeddings else "sentence-transformers"
    status = state.status()
    print(f"[demo] {status['n_entities']} entities, {status['n_facts']} facts, "
          f"{status['n_relations']} relations")
    print(f"[demo] embeddings={backend} raw_dim={encoder.raw_dim} "
          f"| reader={type(pipeline.reader).__name__}")

    if args.ask:
        print(pipeline.ask(args.ask))
        return 0

    if args.repl:
        # EpisodeBuffer threads pronouns and "the company"-style references
        # across turns, so follow-ups work: "Who is Alice Smith's manager?"
        # then "Where does he work?"
        from nexus20.episode import EpisodeBuffer
        episode = EpisodeBuffer(session_id="demo")
        print("Ask a question, or Ctrl+C to exit. Follow-ups keep context.")
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not question:
                continue
            print(f"  {pipeline.ask(question, episode=episode)}")

    for question in DEMO_QUESTIONS:
        result = pipeline.ask(question)
        print(f"  {question}")
        print(f"    -> {_render(result)}")
    return 0


def _render(result) -> str:
    """One line per result, across Answer | AnswerSet | ClarificationRequest.

    A ClarificationRequest is a designed outcome, not an error: the walk found
    several candidates above threshold and is asking which you meant.
    """
    if result is None:
        return "(no answer)"
    options = getattr(result, "options", None)
    if options is not None:
        listed = ", ".join(
            f"{o['value']} ({o['confidence']:.2f})" for o in options
        )
        return f"clarify [{getattr(result, 'reason', '')}]: {listed}"
    values = getattr(result, "values", None)
    if values is not None:
        return f"set: {', '.join(str(v) for v in values)}"
    value = getattr(result, "value", None)
    if value is None:
        return f"(abstained) [{getattr(result, 'reason', '') or 'no reason given'}]"
    confidence = getattr(result, "confidence", None)
    suffix = f"  (confidence={confidence:.2f})" if confidence is not None else ""
    return f"{value}{suffix}"


if __name__ == "__main__":
    raise SystemExit(main())

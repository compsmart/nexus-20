"""SLM-driven fact extractor — drop-in for GeminiExtractor.

Same surface (extract / extract_stream → list[ExtractedTriple]) but talks to
a local Ollama-served instruct model (default qwen36-text). No API key, no
quota, free to run. Reuses the existing canonicalizer prompts and
JSON-triple parser from extraction.py.

Selection:
- NEXUS20_EXTRACTOR=slm  → SlmExtractor (default)
- NEXUS20_EXTRACTOR=gemini → GeminiExtractor (legacy / fallback)
- NEXUS20_OLLAMA_MODEL    → override SLM model id (default qwen36-text)
- NEXUS20_OLLAMA_HOST     → override Ollama host
- NEXUS20_EXTRACT_PASSES  → 1 or 2 (default 2; option A2 is the 1-pass variant)
- NEXUS20_EXTRACT_JSON_MODE = 1 → use Ollama format=json (option A4)
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

from .canonicalizer import (
    CANONICAL_RELATIONS,
    build_constrained_extraction_prompt,
    build_constrained_enrichment_prompt,
)
from .extraction import ExtractedTriple, _deduplicate, _parse_json_triples
from . import ollama_client

logger = logging.getLogger("nexus20.extraction_slm")

_PASS1 = build_constrained_extraction_prompt(CANONICAL_RELATIONS)
_PASS2 = build_constrained_enrichment_prompt(CANONICAL_RELATIONS)

EXTRACT_SYSTEM = (
    "You are a precise factual-triple extractor. "
    "Output ONLY a single JSON array of objects with keys: "
    "subject, relation, object, confidence. "
    "Do not include prose, markdown, or explanations."
)


class SlmExtractor:
    """Two-pass (or one-pass) SLM extraction → list[ExtractedTriple]."""

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        *,
        passes: Optional[int] = None,
        json_format: Optional[bool] = None,
        min_confidence: float = 0.0,
        max_new_tokens: int = 2048,
        num_ctx: int = 8192,
    ) -> None:
        self.model = model or os.environ.get("NEXUS20_OLLAMA_MODEL", "qwen36-text")
        self.host = host or os.environ.get("NEXUS20_OLLAMA_HOST", "http://localhost:11434")
        self.passes = passes if passes is not None else int(
            os.environ.get("NEXUS20_EXTRACT_PASSES", "2")
        )
        if json_format is None:
            self.json_format = os.environ.get("NEXUS20_EXTRACT_JSON_MODE", "0") == "1"
        else:
            self.json_format = json_format
        self.min_confidence = min_confidence
        self.max_new_tokens = max_new_tokens
        self.num_ctx = num_ctx

    # ── public API ────────────────────────────────────────────────────────

    def extract(self, text: str, *, domain: str = "", source: str = "") -> list[ExtractedTriple]:
        logger.info("extract: starting (%d chars, model=%s, passes=%d, domain=%s)",
                    len(text), self.model, self.passes, domain)
        t0 = time.monotonic()
        raw1 = self._call(_PASS1.format(text=text))
        pass1 = _parse_json_triples(raw1, domain=domain, source=source)
        logger.info("extract: pass 1 → %d triples", len(pass1))

        if self.passes >= 2:
            existing = json.dumps(
                [{"subject": t.subject, "relation": t.relation, "object": t.object}
                 for t in pass1],
                indent=2,
            )
            raw2 = self._call(_PASS2.format(text=text, existing=existing))
            pass2 = _parse_json_triples(raw2, domain=domain, source=source)
            logger.info("extract: pass 2 → %d triples", len(pass2))
        else:
            pass2 = []

        merged = _deduplicate(pass1 + pass2)
        if self.min_confidence > 0.0:
            merged = [t for t in merged if t.confidence >= self.min_confidence]
        logger.info("extract: final → %d triples in %.2fs",
                    len(merged), time.monotonic() - t0)
        return merged

    def extract_stream(self, text: str, *, domain: str = "", source: str = ""):
        """SSE-style event stream mirroring GeminiExtractor.extract_stream."""
        t0 = time.monotonic()
        pass1: list[ExtractedTriple] = []
        for pass_num in range(1, self.passes + 1):
            yield {"type": "stage", "pass": pass_num}
            if pass_num == 1:
                prompt = _PASS1.format(text=text)
            else:
                prompt = _PASS2.format(
                    text=text,
                    existing=json.dumps(
                        [{"subject": t.subject, "relation": t.relation, "object": t.object}
                         for t in pass1],
                        indent=2,
                    ),
                )

            raw_chunks: list[str] = []
            try:
                for chunk in ollama_client.generate_stream(
                    prompt,
                    max_new_tokens=self.max_new_tokens,
                    system=EXTRACT_SYSTEM,
                    model=self.model,
                    host=self.host,
                    num_ctx=self.num_ctx,
                    json_format=self.json_format,
                ):
                    raw_chunks.append(chunk)
                    yield {"type": "chunk", "text": chunk}
            except Exception as exc:
                yield {"type": "error", "message": str(exc)}
                return

            raw = "".join(raw_chunks)
            yield {"type": "raw", "pass": pass_num, "text": raw}
            triples = _parse_json_triples(raw, domain=domain, source=source)
            yield {"type": "triples", "pass": pass_num, "count": len(triples)}
            if pass_num == 1:
                pass1 = triples
            else:
                pass1 = _deduplicate(pass1 + triples)

        merged = pass1 if self.passes == 1 else pass1
        if self.min_confidence > 0.0:
            merged = [t for t in merged if t.confidence >= self.min_confidence]
        yield {"type": "result", "triples": merged}
        yield {"type": "done", "elapsed_s": round(time.monotonic() - t0, 2)}

    # ── internals ─────────────────────────────────────────────────────────

    def _call(self, prompt: str) -> str:
        return ollama_client.generate(
            prompt,
            max_new_tokens=self.max_new_tokens,
            system=EXTRACT_SYSTEM,
            model=self.model,
            host=self.host,
            num_ctx=self.num_ctx,
            json_format=self.json_format,
        )


# ── factory ────────────────────────────────────────────────────────────────

def make_extractor():
    """Return the configured extractor instance.

    Switched by NEXUS20_EXTRACTOR (default 'slm'). Unknown values fall back
    to 'slm'. If 'gemini' is requested but google-genai or GOOGLE_API_KEY are
    missing, falls back to 'slm' with a warning.
    """
    choice = os.environ.get("NEXUS20_EXTRACTOR", "slm").lower()
    if choice == "gemini":
        try:
            from .extraction import GeminiExtractor
            if not os.environ.get("GOOGLE_API_KEY"):
                logger.warning("NEXUS20_EXTRACTOR=gemini but GOOGLE_API_KEY missing — using slm")
                return SlmExtractor()
            return GeminiExtractor()
        except Exception as exc:
            logger.warning("Gemini extractor unavailable (%s) — using slm", exc)
            return SlmExtractor()
    return SlmExtractor()

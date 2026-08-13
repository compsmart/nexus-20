"""Two-pass Gemini fact extractor for nexus-20.

Same 2-pass approach as nexus-18/extraction.py but outputs triples that the
web server then resolves into EntityIds and nexus-20 Fact objects.

Pass 1: explicit factual triples.
Pass 2: implied/derived facts and relation chains up to 7 hops.

Also includes URL and Wikipedia fetchers (stdlib only — no extra deps).

Requires GOOGLE_API_KEY env var.
"""

from __future__ import annotations

import html
import html.parser
import json
import logging
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional
from urllib.error import URLError
from urllib.parse import quote, urlparse

logger = logging.getLogger("nexus20.extraction")


# ── prompts ───────────────────────────────────────────────────────────────────

from .canonicalizer import CANONICAL_RELATIONS, build_constrained_extraction_prompt, build_constrained_enrichment_prompt

_PASS1 = build_constrained_extraction_prompt(CANONICAL_RELATIONS)

_PASS2 = build_constrained_enrichment_prompt(CANONICAL_RELATIONS)


# ── dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class ExtractedTriple:
    subject: str
    relation: str
    object: str
    confidence: float = 1.0
    source: str = ""
    domain: str = ""


# ── helpers ───────────────────────────────────────────────────────────────────

_LITERAL_RE = re.compile(
    r"""^
    [\d.,\-+%$€£¥\s]+   # pure numbers / currency
    | \d{4}s?            # year or decade
    | (true|false|yes|no)
    $""",
    re.IGNORECASE | re.VERBOSE,
)


def is_likely_literal(s: str) -> bool:
    return bool(_LITERAL_RE.match(s.strip()))


def _parse_json_triples(raw: str, domain: str = "", source: str = "") -> list[ExtractedTriple]:
    raw = re.sub(r"```(?:json)?", "", raw).strip()

    # Find the first '[' and try to decode from there using json.JSONDecoder
    # This avoids catastrophic backtracking from re.search(r"\[.*\]", raw, re.DOTALL)
    # on huge (100K+) responses.
    start = raw.find("[")
    if start == -1:
        logger.warning("parse_json_triples: no '[' found in %d-char response: %.300s",
                       len(raw), raw[:300])
        return []

    decoder = json.JSONDecoder()
    items = None

    # Try decoding from the first '[' — handles both compact and pretty-printed JSON
    try:
        items, _ = decoder.raw_decode(raw, start)
    except (json.JSONDecodeError, ValueError):
        # Fallback 1: try stripping trailing content after last ']'
        end = raw.rfind("]")
        if end > start:
            try:
                items = json.loads(raw[start:end + 1])
            except (json.JSONDecodeError, ValueError):
                items = None

        # Fallback 2: handle truncated output (token budget hit) by scanning
        # for the last complete top-level object and closing the array there.
        # This is what saves us when the SLM ran out of tokens mid-object —
        # we still get every fully-formed triple before the truncation point.
        if items is None:
            items = _recover_truncated_json_array(raw, start)

        if items is None:
            logger.warning("parse_json_triples: JSON decode failed — even truncation "
                           "recovery returned nothing. Response: %d chars, first 300: %.300s",
                           len(raw), raw[:300])
            return []

    if not isinstance(items, list):
        logger.warning("parse_json_triples: decoded value is %s, not list", type(items).__name__)
        return []

    out: list[ExtractedTriple] = []
    skipped = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        subj = str(item.get("subject") or "").strip()
        rel = str(item.get("relation") or item.get("predicate") or "").strip()
        obj = str(item.get("object") or "").strip()
        if not (subj and rel and obj):
            skipped += 1
            continue
        rel = re.sub(r"\s+", "_", rel.lower())
        try:
            conf = float(item.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        out.append(ExtractedTriple(subject=subj, relation=rel, object=obj,
                                   confidence=conf, source=source, domain=domain))
    if skipped:
        logger.info("parse_json_triples: %d items parsed, %d skipped (missing fields)", len(out), skipped)
    return out


def _recover_truncated_json_array(raw: str, start: int) -> list | None:
    """Scan a possibly-truncated JSON array for the last complete object.

    Returns a list containing every fully-formed top-level object before the
    truncation point, or None if nothing was recoverable. Handles the common
    case where the SLM ran out of token budget mid-fact.

    The scanner walks the array body, tracking string state and brace depth
    so it never trips over braces or brackets inside JSON strings.
    """
    n = len(raw)
    i = start + 1  # skip the opening '['
    in_str = False
    esc = False
    depth = 0
    obj_start: int | None = None
    last_complete_end: int = -1
    while i < n:
        c = raw[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                if depth == 0:
                    obj_start = i
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0 and obj_start is not None:
                    last_complete_end = i
                    obj_start = None
            elif c == "]" and depth == 0:
                # Already balanced — stop.
                break
        i += 1
    if last_complete_end < 0:
        return None
    candidate = raw[start:last_complete_end + 1] + "]"
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None


def _deduplicate(triples: list[ExtractedTriple]) -> list[ExtractedTriple]:
    seen: set[tuple[str, str, str]] = set()
    out: list[ExtractedTriple] = []
    for t in triples:
        k = (t.subject.lower(), t.relation.lower(), t.object.lower())
        if k in seen:
            continue
        seen.add(k)
        out.append(t)
    return out


# ── URL / Wikipedia fetchers ──────────────────────────────────────────────────

class _TextStripper(html.parser.HTMLParser):
    """Minimal HTML → plain text stripper (no dependencies)."""

    _SKIP = {"script", "style", "noscript", "nav", "footer", "header",
             "aside", "form", "button", "meta", "link"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._chunks.append(data)

    def get_text(self) -> str:
        text = " ".join(self._chunks)
        text = re.sub(r"\s{3,}", "\n\n", text)
        return text.strip()


def _http_get(url: str, *, timeout: int = 15) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "nexus20-ingester/1.0 (educational; contact: nexus@example.com)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = "utf-8"
        ct = resp.headers.get("Content-Type", "")
        m = re.search(r"charset=([^\s;]+)", ct)
        if m:
            charset = m.group(1).replace('"', "")
        return raw.decode(charset, errors="replace")


def fetch_url(url: str, *, max_chars: int = 12_000) -> str:
    """Fetch a URL and return its plain-text content (HTML stripped)."""
    raw = _http_get(url)
    stripper = _TextStripper()
    stripper.feed(raw)
    text = stripper.get_text()
    return text[:max_chars]


def fetch_wikipedia(title_or_url: str, *, max_chars: int = 12_000) -> tuple[str, str]:
    """Return (plain_text, canonical_title) for a Wikipedia article.

    Accepts either a title string ("Albert Einstein") or a Wikipedia URL.
    Uses the MediaWiki action API with explaintext=1 for clean plain text.
    """
    # Extract article title from URL if needed
    if title_or_url.startswith("http"):
        parsed = urlparse(title_or_url)
        path = parsed.path  # e.g. /wiki/Albert_Einstein
        title_or_url = path.split("/wiki/")[-1].replace("_", " ")

    encoded = quote(title_or_url.replace(" ", "_"))
    api_url = (
        f"https://en.wikipedia.org/w/api.php"
        f"?action=query&prop=extracts&explaintext=1&exintro=0"
        f"&titles={encoded}&format=json&redirects=1"
    )
    raw = _http_get(api_url)
    data = json.loads(raw)
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        if page.get("pageid", -1) == -1:
            raise ValueError(f"Wikipedia article not found: {title_or_url!r}")
        text = page.get("extract", "")
        canonical = page.get("title", title_or_url)
        return text[:max_chars], canonical
    raise ValueError(f"Unexpected Wikipedia API response for {title_or_url!r}")


# ── extractor ─────────────────────────────────────────────────────────────────

class GeminiExtractor:
    """Two-pass Gemini extraction → List[ExtractedTriple]."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash-lite",
        api_key: Optional[str] = None,
        min_confidence: float = 0.0,
    ) -> None:
        self.model_name = model
        self.min_confidence = min_confidence
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import google.genai as genai  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "google-genai not installed. Run: pip install google-genai"
                ) from e
            if not self._api_key:
                raise EnvironmentError(
                    "GOOGLE_API_KEY not set. Export it or pass api_key= to GeminiExtractor."
                )
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _call(self, prompt: str, max_attempts: int = 6) -> str:
        import random
        client = self._get_client()
        from google.genai import types  # type: ignore
        last_err: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                logger.info("Gemini _call attempt %d/%d (model=%s, prompt=%d chars)",
                            attempt + 1, max_attempts, self.model_name, len(prompt))
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                text = response.text or ""
                logger.info("Gemini _call response: %d chars | %.200s",
                            len(text), text[:200])
                return text
            except Exception as e:
                last_err = e
                msg = str(e).upper()
                logger.warning("Gemini _call attempt %d failed: %s", attempt + 1, e)
                transient = any(s in msg for s in (
                    "503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                    "DEADLINE", "INTERNAL", "QUOTA"))
                if not transient and attempt > 0:
                    raise
            delay = min(30.0, 1.5 * (2 ** attempt)) + random.uniform(0, 1.0)
            time.sleep(delay)
        if last_err:
            raise last_err
        return ""

    def extract(self, text: str, *, domain: str = "", source: str = "") -> list[ExtractedTriple]:
        """Two-pass extraction. Returns deduplicated list."""
        logger.info("extract: starting 2-pass extraction (%d chars, domain=%s)", len(text), domain)
        raw1 = self._call(_PASS1.format(text=text))
        pass1 = _parse_json_triples(raw1, domain=domain, source=source)
        logger.info("extract: pass 1 → %d triples from %d-char response", len(pass1), len(raw1))

        existing_json = json.dumps(
            [{"subject": t.subject, "relation": t.relation, "object": t.object}
             for t in pass1],
            indent=2,
        )
        raw2 = self._call(_PASS2.format(text=text, existing=existing_json))
        pass2 = _parse_json_triples(raw2, domain=domain, source=source)
        logger.info("extract: pass 2 → %d triples from %d-char response", len(pass2), len(raw2))

        merged = _deduplicate(pass1 + pass2)
        if self.min_confidence > 0.0:
            merged = [t for t in merged if t.confidence >= self.min_confidence]
        logger.info("extract: final → %d triples (after dedup + confidence filter)", len(merged))
        return merged

    def extract_stream(self, text: str, *, domain: str = "", source: str = ""):
        """Two-pass extraction yielding SSE-style progress events.

        Yields dicts:
          {"type": "stage", "pass": 1|2}
          {"type": "chunk", "text": "..."}          – streamed text fragment
          {"type": "raw", "pass": 1|2, "text": "..."} – complete raw response
          {"type": "triples", "pass": 1|2, "count": N}
          {"type": "result", "triples": [...]}
          {"type": "error", "message": "..."}
          {"type": "done", "elapsed_s": ...}
        """
        import random as _random
        start = time.monotonic()
        client = self._get_client()
        from google.genai import types as _types

        for pass_num in (1, 2):
            yield {"type": "stage", "pass": pass_num}
            prompt = (_PASS1 if pass_num == 1 else _PASS2).format(
                text=text,
                existing=json.dumps(
                    [{"subject": t.subject, "relation": t.relation, "object": t.object}
                     for t in (pass1 if pass_num > 1 else [])],
                    indent=2,
                ) if pass_num > 1 else "",
            )

            raw_chunks: list[str] = []
            for attempt in range(6):
                try:
                    stream = client.models.generate_content_stream(
                        model=self.model_name,
                        contents=prompt,
                        config=_types.GenerateContentConfig(temperature=0.0),
                    )
                    for chunk in stream:
                        txt = chunk.text or ""
                        if txt:
                            raw_chunks.append(txt)
                            yield {"type": "chunk", "text": txt}
                    break
                except Exception as e:
                    msg = str(e).upper()
                    transient = any(s in msg for s in (
                        "503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                        "DEADLINE", "INTERNAL", "QUOTA"))
                    if not transient or attempt >= 5:
                        yield {"type": "error", "message": str(e)}
                        return
                    delay = min(30.0, 1.5 * (2 ** attempt)) + _random.uniform(0, 1.0)
                    time.sleep(delay)

            raw = "".join(raw_chunks)
            yield {"type": "raw", "pass": pass_num, "text": raw}

            if pass_num == 1:
                pass1 = _parse_json_triples(raw, domain=domain, source=source)
                yield {"type": "triples", "pass": 1, "count": len(pass1)}
            else:
                pass2 = _parse_json_triples(raw, domain=domain, source=source)
                yield {"type": "triples", "pass": 2, "count": len(pass2)}

        merged = _deduplicate(pass1 + pass2)
        if self.min_confidence > 0.0:
            merged = [t for t in merged if t.confidence >= self.min_confidence]
        yield {"type": "result", "triples": merged}
        yield {"type": "done", "elapsed_s": round(time.monotonic() - start, 2)}

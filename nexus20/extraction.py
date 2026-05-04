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
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional
from urllib.error import URLError
from urllib.parse import quote, urlparse


# ── prompts ───────────────────────────────────────────────────────────────────

_PASS1 = """You are a precise knowledge extractor. Extract ALL explicit factual triples from the text below.

For each fact output a JSON object with these fields:
  subject    – named entity or actor
  relation   – short snake_case relationship (e.g. founded_by, born_in, ceo_of)
  object     – named entity, value, or literal (years, numbers are fine as strings)
  confidence – float 0–1 (1.0 for stated facts, 0.7–0.9 for near-certain inferences)

Output a JSON array. Extract as many facts as possible.

Text:
{text}

JSON array:"""

_PASS2 = """You are a knowledge enrichment specialist.
Below is a text and the explicit facts already extracted from it.

Find facts that were MISSED, IMPLIED, or can be DERIVED by chaining the explicit facts.
Derive multi-hop facts where the chain is clear (up to 7 hops).
Do NOT repeat already extracted facts.

Output a JSON array of additional facts (same format: subject, relation, object, confidence).

Text:
{text}

Already extracted facts:
{existing}

Additional JSON array:"""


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
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group())
    except (json.JSONDecodeError, ValueError):
        return []
    out: list[ExtractedTriple] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        subj = str(item.get("subject") or "").strip()
        # accept both "relation" and legacy "predicate" keys
        rel = str(item.get("relation") or item.get("predicate") or "").strip()
        obj = str(item.get("object") or "").strip()
        if not (subj and rel and obj):
            continue
        rel = re.sub(r"\s+", "_", rel.lower())  # normalise to snake_case
        try:
            conf = float(item.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        out.append(ExtractedTriple(subject=subj, relation=rel, object=obj,
                                   confidence=conf, source=source, domain=domain))
    return out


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
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                return response.text or ""
            except Exception as e:
                last_err = e
                msg = str(e).upper()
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
        raw1 = self._call(_PASS1.format(text=text))
        pass1 = _parse_json_triples(raw1, domain=domain, source=source)

        existing_json = json.dumps(
            [{"subject": t.subject, "relation": t.relation, "object": t.object}
             for t in pass1],
            indent=2,
        )
        raw2 = self._call(_PASS2.format(text=text, existing=existing_json))
        pass2 = _parse_json_triples(raw2, domain=domain, source=source)

        merged = _deduplicate(pass1 + pass2)
        if self.min_confidence > 0.0:
            merged = [t for t in merged if t.confidence >= self.min_confidence]
        return merged

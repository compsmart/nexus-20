"""Gemini embedding + LLM backends, and .env loading.

This is the deployment path for hosting NEXUS-20 on a web server that cannot
run local embedding models: everything heavy moves to the Gemini API and the
process keeps a small footprint.

Configuration (via a `.env` file at the repo root, or real environment vars):

    GOOGLE_API_KEY=...                  # or GEMINI_API_KEY
    NEXUS20_EMBED_PROVIDER=gemini       # gemini | st   (default: gemini if a key is present)
    NEXUS20_EMBED_MODEL=gemini-embedding-001
    NEXUS20_EMBED_DIM=384               # must match the store's vectors
    NEXUS20_READER=gemini               # gemini | qwen | none
    NEXUS20_LLM_MODEL=gemini-2.5-flash-lite

`NEXUS20_EMBED_DIM` matters: gemini-embedding-001 supports Matryoshka output
truncation, so we request 384 dimensions -- the `raw_dim` the HRR random
projection and ZCA whitening in `encoder.py` were built around. Gemini slots
in without touching the HRR substrate. Re-fit ZCA after changing it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_LLM_MODEL = "gemini-2.5-flash-lite"
DEFAULT_EMBED_DIM = 384


# ── .env ─────────────────────────────────────────────────────────────────────

def load_env(path: Optional[Path] = None) -> None:
    """Load KEY=VALUE lines from `.env` into os.environ.

    Real environment variables always win, so a container's injected secrets
    are never clobbered by a stray committed file. No dependency on
    python-dotenv -- this is deliberately stdlib-only.
    """
    env_path = Path(path) if path else REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def api_key() -> str:
    """The Gemini API key, or "" if none is configured."""
    load_env()
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""


def gemini_available() -> bool:
    return bool(api_key())


def _client():
    import google.genai as genai
    key = api_key()
    if not key:
        raise RuntimeError(
            "No Gemini API key. Set GOOGLE_API_KEY (or GEMINI_API_KEY) in the "
            "environment or in a .env file at the repo root. See .env.example."
        )
    return genai.Client(api_key=key)


def _retry(fn, *, attempts: int = 4, base_delay: float = 1.0):
    """Exponential backoff over transient API failures."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - the SDK raises a wide range
            last = exc
            if i == attempts - 1:
                break
            time.sleep(base_delay * (2 ** i))
    raise RuntimeError(f"Gemini call failed after {attempts} attempts: {last}") from last


# ── embeddings ───────────────────────────────────────────────────────────────

class GeminiEmbeddings:
    """Batched, disk-cached `gemini-embedding-001` client.

    This is the raw-embedding backend for `TextEncoder`: it replaces the
    sentence-transformer forward pass, and everything downstream (ZCA
    whitening, the random projection into HRR space, `symbol()`) is unchanged.

    Vectors come back UNNORMALIZED. The cache is keyed on model+dim+text so
    changing either does not silently reuse stale vectors, and it survives
    restarts so a redeploy does not re-bill the whole corpus.
    """

    name = "gemini"

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        dim: int = DEFAULT_EMBED_DIM,
        cache_path: Optional[Path] = None,
        batch_size: int = 32,
    ):
        self.model = model
        self.dim = int(dim)
        self.batch_size = batch_size
        self._cache_path = (
            Path(cache_path) if cache_path
            else Path.home() / ".cache" / "nexus20" / "gemini_embeddings.json"
        )
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._client_obj = None
        self._dirty = False
        self._load_cache()

    def _get_client(self):
        if self._client_obj is None:
            self._client_obj = _client()
        return self._client_obj

    def _key(self, text: str) -> str:
        return hashlib.sha256(
            f"{self.model}:{self.dim}::{text}".encode("utf-8")
        ).hexdigest()

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            for k, b64 in data.items():
                self._cache[k] = np.frombuffer(
                    base64.b64decode(b64), dtype=np.float32
                ).copy()
        except Exception:
            self._cache = {}

    def save_cache(self) -> None:
        if not self._dirty:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            data = {
                k: base64.b64encode(v.astype(np.float32).tobytes()).decode("ascii")
                for k, v in self._cache.items()
            }
            self._dirty = False
        tmp = self._cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self._cache_path)

    def _embed_remote(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()

        def _call():
            return client.models.embed_content(
                model=self.model,
                contents=texts,
                config={"output_dimensionality": self.dim},
            )

        response = _retry(_call)
        return np.array([e.values for e in response.embeddings], dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        keys = [self._key(t) for t in texts]
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        misses: List[int] = []
        with self._lock:
            for i, k in enumerate(keys):
                hit = self._cache.get(k)
                if hit is not None:
                    out[i] = hit
                else:
                    misses.append(i)

        for start in range(0, len(misses), self.batch_size):
            chunk = misses[start:start + self.batch_size]
            vecs = self._embed_remote([texts[i] for i in chunk])
            with self._lock:
                for idx, vec in zip(chunk, vecs):
                    self._cache[keys[idx]] = vec
                    out[idx] = vec
                self._dirty = True

        if misses:
            self.save_cache()
        return np.stack([v for v in out])  # type: ignore[misc]


# ── reader ───────────────────────────────────────────────────────────────────

class GeminiReader:
    """Answer synthesis over an HRR chain. Same contract as `Qwen3Reader.answer`.

    The extractive reader returns the last object in the walked chain verbatim,
    which is exact when the tree walk completed and useless when it did not.
    Gemini sees the whole chain plus the question, so it also covers the
    paraphrase / alias / relation-synonym gaps that are this architecture's
    documented standalone weakness.
    """

    def __init__(self, model: str = DEFAULT_LLM_MODEL, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self._client_obj = None

    def _get_client(self):
        if self._client_obj is None:
            self._client_obj = _client()
        return self._client_obj

    def answer(self, question, chain) -> Optional[str]:
        if not chain:
            return None

        lines = []
        for step in chain:
            if isinstance(step, dict):
                lines.append(
                    f"{step.get('subject')} --[{step.get('relation')}]--> {step.get('object')}"
                )
            else:
                lines.append(str(step))
        evidence = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))

        prompt = (
            "You answer questions using ONLY the retrieved fact chain below.\n"
            "Reply with the answer entity alone -- no sentence, no explanation.\n"
            "If the chain does not contain the answer, reply with the single "
            "word: NULL\n\n"
            f"Fact chain:\n{evidence}\n\nQuestion: {question}\nAnswer:"
        )

        client = self._get_client()

        def _call():
            return client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"temperature": self.temperature, "max_output_tokens": 256},
            )

        text = (_retry(_call).text or "").strip().split("\n")[0].strip()
        text = text.strip('"').strip("'").rstrip(".")
        return None if text.upper() == "NULL" or not text else text


# ── factories ────────────────────────────────────────────────────────────────

def make_embeddings(spec: Optional[str] = None):
    """Resolve the raw-embedding backend, or None to use sentence-transformers.

    "gemini" -> GeminiEmbeddings (hosted, no local model)
    "st"     -> None, meaning TextEncoder loads its own local model

    Default is "gemini" when an API key is available, otherwise "st" -- so a
    server with a key configured needs no extra wiring, and a laptop without
    one still works offline.
    """
    load_env()
    spec = spec or os.environ.get("NEXUS20_EMBED_PROVIDER") or (
        "gemini" if gemini_available() else "st"
    )
    if spec == "gemini":
        return GeminiEmbeddings(
            model=os.environ.get("NEXUS20_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            dim=int(os.environ.get("NEXUS20_EMBED_DIM", DEFAULT_EMBED_DIM)),
        )
    if spec in ("st", "sentence-transformers", "minilm"):
        return None
    raise ValueError(f"Unrecognised NEXUS20_EMBED_PROVIDER: {spec!r}")


def make_reader(spec: Optional[str] = None):
    """Resolve the reader. "gemini" | "extractive" | "none"."""
    load_env()
    spec = spec or os.environ.get("NEXUS20_READER") or (
        "gemini" if gemini_available() else "extractive"
    )
    if spec == "none":
        return None
    if spec == "gemini":
        return GeminiReader(model=os.environ.get("NEXUS20_LLM_MODEL", DEFAULT_LLM_MODEL))
    if spec in ("extractive", "qwen"):
        from nexus20.reader import ExtractiveReader
        return ExtractiveReader()
    raise ValueError(f"Unrecognised NEXUS20_READER: {spec!r}")

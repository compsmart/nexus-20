"""Embedding, whitening, projection, and HRR symbol encoding.

Default encoder is MiniLM-L6-v2 (384-dim). Override via env:

  NEXUS20_EMBED_MODEL    sentence-transformers model id
  NEXUS20_EMBED_RAW_DIM  raw_dim of that model (must match)
  NEXUS20_EMBED_PREFIX_Q query-side prefix (e.g. "query: " for E5)
  NEXUS20_EMBED_PREFIX_D document-side prefix (e.g. "passage: " for E5)

The HRR output_dim is fixed at 2048 via a deterministic random projection
keyed by `seed`; the substrate is dim-agnostic as long as raw_dim is set
correctly. After swapping models you must re-fit ZCA on a representative
corpus (use scripts/refit_encoder.py).

The hash fallback is retained only so unit tests can run without a model
download.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


# ── env-driven defaults ──────────────────────────────────────────────────────

_DEFAULT_MODEL = os.environ.get(
    "NEXUS20_EMBED_MODEL", "Snowflake/snowflake-arctic-embed-s"
)
_DEFAULT_RAW_DIM = int(os.environ.get("NEXUS20_EMBED_RAW_DIM", "384"))
_DEFAULT_PREFIX_Q = os.environ.get("NEXUS20_EMBED_PREFIX_Q", "")
_DEFAULT_PREFIX_D = os.environ.get("NEXUS20_EMBED_PREFIX_D", "")

# Known-model raw_dim hints — used only as a sanity check / convenience.
_KNOWN_DIMS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "intfloat/e5-small-v2": 384,
    "intfloat/e5-base-v2": 768,
    "nomic-ai/nomic-embed-text-v1.5": 768,
    "Snowflake/snowflake-arctic-embed-s": 384,
}


def _hash_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic fallback embedding based on hashed character n-grams."""
    vec = np.zeros(dim, dtype=np.float32)
    normalized = " ".join(text.lower().replace("_", " ").split())
    tokens = normalized.split()
    grams = tokens + [" ".join(tokens[i : i + 2]) for i in range(max(0, len(tokens) - 1))]
    grams += [normalized[i : i + 3] for i in range(max(0, len(normalized) - 2))]
    for gram in grams or [normalized]:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@dataclass
class TextEncoder:
    """SBERT-family encoder + ZCA + random projection.

    Defaults read from env (NEXUS20_EMBED_*); pass kwargs to override per-instance.
    Hash fallback only when model load fails (keeps unit tests runnable offline).
    """

    model_name: str = field(default_factory=lambda: _DEFAULT_MODEL)
    raw_dim: int = field(default_factory=lambda: _DEFAULT_RAW_DIM)
    output_dim: int = 2048
    seed: int = 20
    use_sentence_transformer: bool = True
    zca_eps: float = 1e-4
    query_prefix: str = field(default_factory=lambda: _DEFAULT_PREFIX_Q)
    document_prefix: str = field(default_factory=lambda: _DEFAULT_PREFIX_D)
    embeddings: object | None = None
    _model: object | None = field(default=None, init=False, repr=False)
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _zca: np.ndarray | None = field(default=None, init=False, repr=False)
    _projection: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Sanity check raw_dim against known models
        expected = _KNOWN_DIMS.get(self.model_name)
        if expected is not None and expected != self.raw_dim:
            import logging
            logging.getLogger("nexus20.encoder").warning(
                "raw_dim=%d does not match known dim=%d for %s; using raw_dim=%d",
                self.raw_dim, expected, self.model_name, self.raw_dim,
            )

        if self.embeddings is None:
            # Hosted Gemini when NEXUS20_EMBED_PROVIDER=gemini (or a key is
            # present and nothing is set); None means fall through to local.
            from .gemini_backend import make_embeddings
            try:
                self.embeddings = make_embeddings()
            except Exception:
                self.embeddings = None
        if self.embeddings is not None:
            self.raw_dim = int(getattr(self.embeddings, "dim", self.raw_dim))

        rng = np.random.default_rng(self.seed)
        self._projection = (
            rng.normal(size=(self.raw_dim, self.output_dim)).astype(np.float32)
            / math.sqrt(self.raw_dim)
        )
        if self.embeddings is not None:
            pass  # hosted backend; no local model to load
        elif self.use_sentence_transformer:
            try:
                from sentence_transformers import SentenceTransformer
                kwargs = {}
                # nomic-embed needs trust_remote_code
                if "nomic" in self.model_name.lower():
                    kwargs["trust_remote_code"] = True
                self._model = SentenceTransformer(self.model_name, **kwargs)
            except Exception:
                self._model = None

    def raw_encode(self, texts: Sequence[str], *, kind: str = "passage") -> np.ndarray:
        """Encode raw text. ``kind`` is "query" or "passage" — controls prefix."""
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]
        if self.embeddings is not None:
            return self.embeddings.embed_batch(list(prepared)).astype(np.float32)
        if self._model is not None:
            emb = self._model.encode(list(prepared), convert_to_numpy=True, normalize_embeddings=False)
            return np.asarray(emb, dtype=np.float32)
        return np.vstack([_hash_embedding(text, self.raw_dim) for text in prepared]).astype(np.float32)

    def fit(self, texts: Iterable[str]) -> "TextEncoder":
        matrix = self.raw_encode(list(dict.fromkeys(texts)))
        if len(matrix) == 0:
            self._mean = np.zeros(self.raw_dim, dtype=np.float32)
            self._zca = np.eye(self.raw_dim, dtype=np.float32)
            return self

        self._mean = matrix.mean(axis=0)
        centered = matrix - self._mean
        cov = (centered.T @ centered) / max(1, len(matrix) - 1)
        u, s, _ = np.linalg.svd(cov + self.zca_eps * np.eye(cov.shape[0]), full_matrices=False)
        self._zca = (u @ np.diag(1.0 / np.sqrt(s + self.zca_eps)) @ u.T).astype(np.float32)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raw = self.raw_encode(texts)
        if self._mean is None or self._zca is None:
            self.fit(texts)
        assert self._mean is not None and self._zca is not None
        whitened = (raw - self._mean) @ self._zca
        projected = whitened @ self._projection
        return projected.astype(np.float32)

    def symbol(self, text: str) -> np.ndarray:
        """Unitary HRR vector so circular correlation is a stable inverse."""
        vec = self.encode([text])[0]
        spectrum = np.fft.fft(vec)
        phases = spectrum / np.maximum(np.abs(spectrum), 1e-12)
        unitary = np.fft.ifft(phases).real.astype(np.float32)
        norm = np.linalg.norm(unitary)
        return unitary / norm if norm > 0 else unitary


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    qn = np.linalg.norm(query)
    mn = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(qn * mn, 1e-12)
    return (matrix @ query) / denom

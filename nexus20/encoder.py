"""Embedding, whitening, projection, and HRR symbol encoding.

Copied from nexus-19 with use_sentence_transformer=True as the default. The hash
fallback is retained only so unit tests can run without a model download.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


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
    """MiniLM + ZCA + random projection. Hash fallback only when model load fails."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    raw_dim: int = 384
    output_dim: int = 2048
    seed: int = 20
    use_sentence_transformer: bool = True
    zca_eps: float = 1e-4
    _model: object | None = field(default=None, init=False, repr=False)
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _zca: np.ndarray | None = field(default=None, init=False, repr=False)
    _projection: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self._projection = (
            rng.normal(size=(self.raw_dim, self.output_dim)).astype(np.float32)
            / math.sqrt(self.raw_dim)
        )
        if self.use_sentence_transformer:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except Exception:
                self._model = None

    def raw_encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is not None:
            emb = self._model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=False)
            return np.asarray(emb, dtype=np.float32)
        return np.vstack([_hash_embedding(text, self.raw_dim) for text in texts]).astype(np.float32)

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

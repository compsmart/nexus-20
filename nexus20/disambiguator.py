"""Surface-form → entity-id resolver.

Wraps EntityTable.resolve and decides when to ask for clarification rather than
silently picking. Falls back to embedding-cosine matching when exact alias
lookup fails — this lets paraphrases and entity aliases (USA↔United States,
Zuck↔Mark Zuckerberg) resolve without a hand-curated alias table, the way
n18's MiniLM-backed retrieval handles them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .encoder import TextEncoder, cosine_scores
from .ids import EntityId, EntityTable


@dataclass
class DisambiguationResult:
    candidates: list[tuple[EntityId, float]]
    ambiguous: bool


class Disambiguator:
    def __init__(
        self,
        table: EntityTable,
        *,
        ambiguity_margin: float = 0.05,
        encoder: TextEncoder | None = None,
        cosine_threshold: float = 0.45,
        cosine_top_k: int = 3,
    ) -> None:
        self.table = table
        self.ambiguity_margin = ambiguity_margin
        self.encoder = encoder
        self.cosine_threshold = cosine_threshold
        self.cosine_top_k = cosine_top_k
        self._eid_index: list[EntityId] = []
        self._eid_matrix: np.ndarray | None = None
        if self.encoder is not None:
            self._build_eid_matrix()

    def _build_eid_matrix(self) -> None:
        if self.encoder is None:
            return
        eids = self.table.all_eids()
        if not eids:
            self._eid_index = []
            self._eid_matrix = None
            return
        labels = [self.table.label(e) for e in eids]
        # Fit encoder on entity labels (idempotent if already fit).
        self.encoder.fit(labels)
        self._eid_index = list(eids)
        self._eid_matrix = np.vstack([self.encoder.symbol(l) for l in labels]).astype(np.float32)

    def resolve(
        self,
        surface: str,
        *,
        context: Mapping[str, object] | None = None,
    ) -> DisambiguationResult:
        candidates = self.table.resolve(surface, context=context)
        if not candidates and self.encoder is not None and self._eid_matrix is not None and len(self._eid_index):
            candidates = self._cosine_fallback(surface)
        if not candidates:
            return DisambiguationResult(candidates=[], ambiguous=False)
        if len(candidates) == 1:
            return DisambiguationResult(candidates=candidates, ambiguous=False)
        top = candidates[0][1]
        within = [c for c in candidates if abs(c[1] - top) <= self.ambiguity_margin]
        ambiguous = len(within) > 1
        return DisambiguationResult(candidates=candidates, ambiguous=ambiguous)

    def _cosine_fallback(self, surface: str) -> list[tuple[EntityId, float]]:
        assert self.encoder is not None
        assert self._eid_matrix is not None
        q = self.encoder.symbol(surface)
        scores = cosine_scores(q, self._eid_matrix)
        order = np.argsort(scores)[::-1][: self.cosine_top_k]
        out: list[tuple[EntityId, float]] = []
        for i in order:
            s = float(scores[int(i)])
            if s < self.cosine_threshold:
                break
            out.append((self._eid_index[int(i)], s))
        return out

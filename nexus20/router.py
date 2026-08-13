"""Sentence-level fact router (mirrors nexus-18's MiniLM cosine NN).

The walker's `_pick_relations` previously cosined bare relation tokens
("founded_by", "ceo_is") against a question. That loses too much context: the
strongest signal for "Who started OpenAI?" is not at the predicate-name level
("started" vs "founded_by") but at the fact-sentence level ("openai founded by
sam_altman" — which MiniLM understands "started" to be near).

This router builds, per fact, a sentence-form embedding `enc("subj pred obj")`
and exposes:
- `route(question, top_k)` over all facts
- `route_from_subjects(subject_keys, question, top_k)` filtered to facts whose
  subject is one of the given keys.

Use cases in n20:
- Parser fallback: when lexical relation matching fails, route the question
  and take the top fact's predicate as the suggested relation.
- Walker hop selection: when neither direct fact-index nor schema-walk
  produces a candidate, rank facts emanating from the current node by their
  sentence-cosine to the question and use those as candidate relations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .encoder import TextEncoder, cosine_scores
from .hrr_store import Fact, HRRStore, _key
from .ids import EntityId, EntityTable


@dataclass
class FactHit:
    fact: Fact
    score: float


def _render_fact(fact: Fact, table: EntityTable) -> str:
    def _label(value):
        if isinstance(value, EntityId):
            try:
                return table.label(value)
            except KeyError:
                return value.eid
        return str(value)

    pred = fact.relation.replace("_", " ")
    return f"{_label(fact.subject)} {pred} {_label(fact.object)}"


class FactRouter:
    def __init__(self, store: HRRStore, table: EntityTable,
                 encoder: TextEncoder | None = None) -> None:
        self.store = store
        self.table = table
        self.encoder = encoder or store.encoder
        self._facts: list[Fact] = []
        self._sentences: list[str] = []
        self._matrix: np.ndarray | None = None
        self._subject_to_indices: dict[str, list[int]] = {}
        self.refresh()

    def refresh(self) -> None:
        self._facts = list(self.store.facts)
        self._sentences = [_render_fact(f, self.table) for f in self._facts]
        if not self._sentences:
            self._matrix = None
            self._subject_to_indices = {}
            return
        # Make sure the encoder is fit on a representative population that
        # includes our sentences (idempotent if already fit on store vocab).
        self.encoder.fit(self._sentences)
        # Encode in batch — encoder.encode accepts a sequence.
        self._matrix = self.encoder.encode(self._sentences).astype(np.float32)
        self._subject_to_indices = {}
        for i, fact in enumerate(self._facts):
            self._subject_to_indices.setdefault(_key(fact.subject), []).append(i)

    def _question_vec(self, question: str) -> np.ndarray:
        return self.encoder.encode([question])[0].astype(np.float32)

    def route(self, question: str, *, top_k: int = 5,
              threshold: float = 0.0) -> list[FactHit]:
        if self._matrix is None or len(self._facts) == 0:
            return []
        q = self._question_vec(question)
        scores = cosine_scores(q, self._matrix)
        k = min(top_k, len(scores))
        order = np.argsort(scores)[::-1][:k]
        out: list[FactHit] = []
        for i in order:
            s = float(scores[int(i)])
            if s < threshold:
                break
            out.append(FactHit(fact=self._facts[int(i)], score=s))
        return out

    def route_from_subjects(self, subject_keys: Iterable[str], question: str,
                             *, top_k: int = 5,
                             threshold: float = 0.0) -> list[FactHit]:
        if self._matrix is None:
            return []
        keys = set(subject_keys)
        indices: list[int] = []
        for k in keys:
            indices.extend(self._subject_to_indices.get(k, []))
        if not indices:
            return []
        q = self._question_vec(question)
        sub_matrix = self._matrix[indices]
        scores = cosine_scores(q, sub_matrix)
        order = np.argsort(scores)[::-1][: min(top_k, len(scores))]
        out: list[FactHit] = []
        for j in order:
            s = float(scores[int(j)])
            if s < threshold:
                break
            out.append(FactHit(fact=self._facts[indices[int(j)]], score=s))
        return out


class RawSentenceIndex:
    """Raw-MiniLM sentence-cosine index (mirrors N-18's FactStore routing).

    Encodes fact sentences using the encoder's raw MiniLM output (384-dim)
    without ZCA whitening or random projection. This preserves MiniLM's
    pre-trained paraphrase structure, which the HRR pipeline destroys through
    ZCA→projection→unitary normalization.

    Use as the primary semantic retrieval path; keep FactRouter for HRR
    tie-breaking and multi-hop unbinding.
    """

    def __init__(self, store: HRRStore, table: EntityTable,
                 encoder: TextEncoder | None = None) -> None:
        self.store = store
        self.table = table
        self.encoder = encoder or store.encoder
        self._facts: list[Fact] = []
        self._sentences: list[str] = []
        self._matrix: np.ndarray | None = None
        self._subject_to_indices: dict[str, list[int]] = {}
        self.refresh()

    def refresh(self) -> None:
        self._facts = list(self.store.facts)
        self._sentences = [_render_fact(f, self.table) for f in self._facts]
        if not self._sentences:
            self._matrix = None
            self._subject_to_indices = {}
            return
        # Raw encode — no ZCA, no projection, just MiniLM's native output.
        raw = self.encoder.raw_encode(self._sentences, kind="passage").astype(np.float32)
        # L2-normalize for cosine similarity.
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        self._matrix = raw / norms
        self._subject_to_indices = {}
        for i, fact in enumerate(self._facts):
            self._subject_to_indices.setdefault(_key(fact.subject), []).append(i)

    def _question_vec(self, question: str) -> np.ndarray:
        vec = self.encoder.raw_encode([question], kind="query")[0].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def route(self, question: str, *, top_k: int = 5,
              threshold: float = 0.0) -> list[FactHit]:
        if self._matrix is None or len(self._facts) == 0:
            return []
        q = self._question_vec(question)
        scores = self._matrix @ q
        k = min(top_k, len(scores))
        order = np.argsort(scores)[::-1][:k]
        out: list[FactHit] = []
        for i in order:
            s = float(scores[int(i)])
            if s < threshold:
                break
            out.append(FactHit(fact=self._facts[int(i)], score=s))
        return out

    def route_from_subjects(self, subject_keys: Iterable[str], question: str,
                             *, top_k: int = 5,
                             threshold: float = 0.0) -> list[FactHit]:
        if self._matrix is None:
            return []
        keys = set(subject_keys)
        indices: list[int] = []
        for k in keys:
            indices.extend(self._subject_to_indices.get(k, []))
        if not indices:
            return []
        q = self._question_vec(question)
        sub_matrix = self._matrix[indices]
        scores = sub_matrix @ q
        order = np.argsort(scores)[::-1][: min(top_k, len(scores))]
        out: list[FactHit] = []
        for j in order:
            s = float(scores[int(j)])
            if s < threshold:
                break
            out.append(FactHit(fact=self._facts[indices[int(j)]], score=s))
        return out

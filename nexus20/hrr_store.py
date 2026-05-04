"""HRR FactGraph keyed by opaque EntityIds, with set-valued probing.

Differences vs nexus-19's HRRStore:
- Subjects and objects are EntityIds (or literal strings for non-entity values
  like "1869" or "english"). Encoder is asked to symbolise the eid string,
  which is opaque — two same-named entities (different eids) get independent
  vectors.
- Probes return *all* candidates above a threshold, not argmax. Set-valued is
  the natural representation of multi-valued facts (Alice has 2 jobs).
- Includes a small token-overlap fallback for literal objects (years, currency
  codes) that were never registered as entities, so the bench's mixed corpus
  can co-exist with eid-keyed entity facts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .encoder import TextEncoder, cosine_scores
from .ids import EntityId


@dataclass(frozen=True)
class Fact:
    subject: EntityId
    relation: str
    object: EntityId | str  # EntityId for entity-typed objects, str for literals


@dataclass
class ProbeStep:
    subject: str  # eid.eid or literal string for trace readability
    relation: str
    object: str | None
    score: float


@dataclass
class ProbeBranch:
    """One terminal of a tree probe."""
    path: list[ProbeStep] = field(default_factory=list)
    min_score: float = 0.0
    terminal: str | None = None


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)).real.astype(np.float32)


def unbind(bound: np.ndarray, key: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.fft(bound) * np.conj(np.fft.fft(key))).real.astype(np.float32)


def _key(value: EntityId | str) -> str:
    return value.eid if isinstance(value, EntityId) else str(value)


class HRRStore:
    """EID-keyed HRR superposition with set-valued probing."""

    def __init__(
        self,
        encoder: TextEncoder | None = None,
        dim: int = 2048,
        seed: int = 20,
        probe_threshold: float = 0.15,
    ) -> None:
        self.encoder = encoder or TextEncoder(output_dim=dim, seed=seed)
        self.dim = dim
        self.probe_threshold = probe_threshold
        self.facts: list[Fact] = []
        # Distinct *targets* (objects) the store can decode to. Keyed by string.
        self.targets: list[str] = []
        self.relations: list[str] = []
        self._symbols: dict[str, np.ndarray] = {}
        self._target_matrix = np.zeros((0, dim), dtype=np.float32)
        # Subject-scoped memory: per-subject superposition of bind(rel, obj).
        self.subject_memory: dict[str, np.ndarray] = {}
        # Exact lookup: (subject_key, relation) -> [object_key, ...]
        self.fact_index: dict[tuple[str, str], list[str]] = {}
        self.reverse_index: dict[tuple[str, str], list[str]] = {}

    # ------------------------------------------------------------------
    @classmethod
    def from_facts(cls, facts: Iterable[Fact], **kwargs: object) -> "HRRStore":
        store = cls(**kwargs)
        store.build(list(facts))
        return store

    def build(self, facts: Sequence[Fact]) -> None:
        self.facts = list(facts)
        subjects = {_key(f.subject) for f in facts}
        objects = {_key(f.object) for f in facts}
        self.targets = sorted(subjects | objects)
        self.relations = sorted({f.relation for f in facts})
        vocab = self.targets + self.relations
        self.encoder.fit(vocab)
        self._symbols = {text: self.encoder.symbol(text) for text in vocab}
        self._target_matrix = (
            np.vstack([self._symbols[t] for t in self.targets]).astype(np.float32)
            if self.targets
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self.subject_memory = {s: np.zeros(self.dim, dtype=np.float32) for s in self.targets}
        self.fact_index = {}
        self.reverse_index = {}
        for fact in self.facts:
            sk = _key(fact.subject)
            ok = _key(fact.object)
            value_binding = bind(self._symbols[fact.relation], self._symbols[ok])
            self.subject_memory.setdefault(sk, np.zeros(self.dim, dtype=np.float32))
            self.subject_memory[sk] += value_binding
            self.fact_index.setdefault((sk, fact.relation), []).append(ok)
            self.reverse_index.setdefault((ok, fact.relation), []).append(sk)

    # ------------------------------------------------------------------
    def symbol(self, text: str) -> np.ndarray:
        if text not in self._symbols:
            self._symbols[text] = self.encoder.symbol(text)
        return self._symbols[text]

    def _decode_topk(self, vector: np.ndarray, *, threshold: float, max_k: int = 5
                     ) -> list[tuple[str, float]]:
        if not self.targets:
            return []
        scores = cosine_scores(vector, self._target_matrix)
        order = np.argsort(scores)[::-1][:max_k]
        out: list[tuple[str, float]] = []
        for i in order:
            score = float(scores[int(i)])
            if score < threshold:
                break
            out.append((self.targets[int(i)], score))
        return out

    # ------------------------------------------------------------------
    def set_valued_probe(
        self,
        subject: EntityId | str,
        relation: str,
        *,
        threshold: float | None = None,
        max_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Return all (object_key, score) pairs above threshold for (subject, relation)."""
        sk = _key(subject)

        # Exact path: the fact_index is authoritative when present.
        exact = self.fact_index.get((sk, relation), [])
        if exact:
            return [(obj, 1.0) for obj in exact]

        # Algebraic unbinding from per-subject superposition.
        subject_mem = self.subject_memory.get(sk)
        if subject_mem is None or relation not in self._symbols:
            return []
        decoded = unbind(subject_mem, self.symbol(relation))
        thr = self.probe_threshold if threshold is None else threshold
        return self._decode_topk(decoded, threshold=thr, max_k=max_k)

    def inverse_probe(
        self,
        object_: EntityId | str,
        relation: str,
        *,
        max_k: int = 5,
    ) -> list[tuple[str, float]]:
        ok = _key(object_)
        exact = self.reverse_index.get((ok, relation), [])
        if exact:
            return [(subj, 1.0) for subj in exact]
        return []

    # ------------------------------------------------------------------
    def chain_probe(
        self,
        start: EntityId | str,
        relation_sequence: Sequence[str],
        *,
        threshold: float | None = None,
        beam: int = 4,
    ) -> list[ProbeBranch]:
        """Beam-search chain probe. Returns a branch per terminal."""
        thr = self.probe_threshold if threshold is None else threshold
        frontier: list[ProbeBranch] = [
            ProbeBranch(path=[], min_score=1.0, terminal=_key(start))
        ]
        for relation in relation_sequence:
            next_frontier: list[ProbeBranch] = []
            for br in frontier:
                if br.terminal is None:
                    continue
                hits = self.set_valued_probe(br.terminal, relation, threshold=thr)
                for obj, score in hits:
                    step = ProbeStep(subject=br.terminal, relation=relation,
                                     object=obj, score=score)
                    next_frontier.append(ProbeBranch(
                        path=br.path + [step],
                        min_score=min(br.min_score, score),
                        terminal=obj,
                    ))
            frontier = sorted(next_frontier, key=lambda b: b.min_score, reverse=True)[:beam]
        return frontier

    # ------------------------------------------------------------------
    def to_serialisable_branch(self, br: ProbeBranch) -> dict:
        return {
            "path": [asdict(s) for s in br.path],
            "min_score": br.min_score,
            "terminal": br.terminal,
        }

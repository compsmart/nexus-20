"""Relation schema (type-graph) + answer dataclasses.

`RelationSchema` is built at ingest from observed (subject_type, predicate,
object_type) triples and used by the tree walker to discover transitive
relation paths when the parser-suggested relation doesn't have an outgoing edge
from the current node. This replaces nexus-19's hardcoded `_plan_relations`
shortcuts in a generic, schema-driven way.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


@dataclass
class RelationSchema:
    """Type-graph view of which predicates connect which entity types."""

    # (subj_type, predicate) -> set of object types observed
    edges: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    # subj_type -> set of predicates with at least one observed edge
    predicates_by_type: dict[str, set[str]] = field(default_factory=dict)
    # memoization cache for transitive_paths
    _path_cache: dict[tuple[str, str, int], list[list[str]]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def observe(self, subj_type: str | None, predicate: str, obj_type: str | None) -> None:
        st = subj_type or "_unknown"
        ot = obj_type or "_literal"
        self.edges.setdefault((st, predicate), set()).add(ot)
        self.predicates_by_type.setdefault(st, set()).add(predicate)
        self._path_cache.clear()

    def has_edge(self, subj_type: str | None, predicate: str) -> bool:
        return (subj_type or "_unknown", predicate) in self.edges

    def transitive_paths(
        self,
        from_type: str | None,
        target_predicate: str,
        *,
        max_len: int = 4,
    ) -> list[list[str]]:
        """Return relation sequences that start at `from_type` and end with
        `target_predicate`. BFS over the type-graph. Results are memoized.
        """
        from_type = from_type or "_unknown"
        cache_key = (from_type, target_predicate, max_len)
        if cache_key in self._path_cache:
            return self._path_cache[cache_key]

        result = self._bfs_paths(from_type, target_predicate, max_len)
        self._path_cache[cache_key] = result
        return result

    def _bfs_paths(
        self,
        from_type: str,
        target_predicate: str,
        max_len: int,
    ) -> list[list[str]]:
        if not self.predicates_by_type:
            return []

        results: list[list[str]] = []
        frontier: deque[tuple[str, list[str]]] = deque([(from_type, [])])
        seen: set[tuple[str, tuple[str, ...]]] = set()
        while frontier:
            cur_type, path = frontier.popleft()
            key = (cur_type, tuple(path))
            if key in seen:
                continue
            seen.add(key)

            if path and path[-1] == target_predicate:
                results.append(list(path))
                continue
            if len(path) >= max_len:
                continue

            for predicate in sorted(self.predicates_by_type.get(cur_type, set())):
                next_types = self.edges.get((cur_type, predicate), set())
                if predicate == target_predicate:
                    results.append(path + [predicate])
                    continue
                for nt in sorted(next_types):
                    frontier.append((nt, path + [predicate]))

        seen_chains: set[tuple[str, ...]] = set()
        unique: list[list[str]] = []
        for chain in sorted(results, key=len):
            t = tuple(chain)
            if t in seen_chains:
                continue
            seen_chains.add(t)
            unique.append(chain)
        return unique


# ---------------------------------------------------------------------------
# Answer / AnswerSet / ClarificationRequest schema
# ---------------------------------------------------------------------------


@dataclass
class Provenance:
    source: str = "ingest"
    confidence: float = 1.0
    recorded_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None


@dataclass
class Answer:
    """Single answer (degenerate case of AnswerSet with one entry)."""

    value: str | None
    confidence: float = 0.0
    provenance: list[Provenance] = field(default_factory=list)
    chain: list[dict] = field(default_factory=list)
    reason: str | None = None  # populated for empty answers ("not_found", "abstain")

    @classmethod
    def empty(cls, *, reason: str = "not_found") -> "Answer":
        return cls(value=None, confidence=0.0, reason=reason)


@dataclass
class AnswerSet:
    """Multi-valued answer (Alice has 2 jobs)."""

    answers: list[tuple[str, float]] = field(default_factory=list)  # (value, confidence)
    provenance: list[list[Provenance]] = field(default_factory=list)
    chains: list[list[dict]] = field(default_factory=list)

    def best(self) -> Answer | None:
        if not self.answers:
            return None
        value, conf = self.answers[0]
        return Answer(
            value=value,
            confidence=conf,
            provenance=self.provenance[0] if self.provenance else [],
            chain=self.chains[0] if self.chains else [],
        )


@dataclass
class ClarificationRequest:
    """Asked back to the user when the system can't resolve ambiguity alone."""

    reason: str  # "ambiguous_entity" | "ambiguous_relation_value" | "missing_time" | "conflicting_facts"
    question: str  # rendered disambiguation prompt
    options: list[dict] = field(default_factory=list)

    @classmethod
    def entity(cls, candidates: list[tuple[str, float]],
               surface: str) -> "ClarificationRequest":
        opts = [{"value": v, "confidence": c} for v, c in candidates]
        rendered = ", ".join(o["value"] for o in opts)
        return cls(
            reason="ambiguous_entity",
            question=f"Multiple entities match '{surface}': {rendered}. Which did you mean?",
            options=opts,
        )

    @classmethod
    def relation_value(cls, terminals: dict[str, float],
                       intent_text: str) -> "ClarificationRequest":
        opts = [{"value": v, "confidence": c} for v, c in
                sorted(terminals.items(), key=lambda kv: kv[1], reverse=True)]
        rendered = ", ".join(o["value"] for o in opts)
        return cls(
            reason="ambiguous_relation_value",
            question=f"Multiple values found for '{intent_text}': {rendered}. Which did you mean?",
            options=opts,
        )

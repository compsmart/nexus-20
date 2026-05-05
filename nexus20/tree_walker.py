"""Iterative parser-probe tree walker (D-3164 Method C, on HRR).

The user's vision in plain code:
- Start at the disambiguated subject EID.
- At each step pick the next relation: prefer parser-suggested if it grounds,
  else use the schema to find a transitive path that ends at one of the
  parser-suggested relations.
- Probe set-valued. Branch on multi-valued results.
- Stop when the chain has consumed all parser-suggested relations or hit
  max_depth.

This replaces nexus-19's one-shot `chain_probe(start, [r1, r2, ...])` —
which required the parser to give the algebraically-correct relation list up
front, a problem the lab proved structurally unsolvable (D-3097/D-3278).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .encoder import cosine_scores
from .hrr_store import HRRStore, ProbeStep
from .ids import EntityId, EntityTable
from .intent_parser import Intent
from .router import FactRouter
from .schema import RelationSchema


@dataclass
class ChainResult:
    path: list[ProbeStep] = field(default_factory=list)
    min_score: float = 1.0
    terminal: str | None = None  # eid or literal string

    @property
    def hops(self) -> int:
        return len(self.path)


class TreeWalker:
    def __init__(
        self,
        store: HRRStore,
        schema: RelationSchema,
        table: EntityTable,
        *,
        max_depth: int = 4,
        beam: int = 4,
        threshold: Optional[float] = None,
        router: FactRouter | None = None,
    ) -> None:
        self.store = store
        self.schema = schema
        self.table = table
        self.max_depth = max_depth
        self.beam = beam
        self.threshold = threshold
        self.router = router
        self._current_question: str = ""

    # ------------------------------------------------------------------
    def walk(self, intent: Intent, root_eids: list[EntityId]) -> list[ChainResult]:
        if not root_eids:
            return []
        self._current_question = intent.raw_question or ""
        self.store.begin_query()
        suggested = list(intent.relation_phrases)
        # Router-driven seed: if the parser produced no relations and we have
        # a router, ask it which relations are most likely from any of the
        # candidate roots.
        if not suggested and self.router is not None:
            roots_keys = [eid.eid for eid in root_eids]
            hits = self.router.route_from_subjects(roots_keys, self._current_question, top_k=2)
            suggested = list(dict.fromkeys(h.fact.relation for h in hits))
        # If the parser suggested no relations at all, walk one step using
        # whatever the subject can do (last-resort).
        if not suggested:
            return self._open_walk(root_eids)

        # Initialise frontier: one branch per root entity.
        frontier: list[ChainResult] = [
            ChainResult(path=[], min_score=1.0, terminal=eid.eid) for eid in root_eids
        ]
        # Track which suggested relations have been consumed per branch — we
        # carry remaining-suggested in a parallel list since ChainResult is
        # frozen-shape; here we use a tuple state.
        states: list[tuple[ChainResult, list[str]]] = [
            (br, list(suggested)) for br in frontier
        ]
        completed: list[ChainResult] = []
        # Cache _pick_relations results for (terminal, target_relation) pairs
        # seen in this walk — avoids re-running schema BFS and router per branch.
        _pick_cache: dict[tuple[str, str], list[str]] = {}

        for _ in range(self.max_depth):
            if not states:
                break
            next_states: list[tuple[ChainResult, list[str]]] = []
            for br, remaining in states:
                if br.terminal is None:
                    continue
                if not remaining:
                    completed.append(br)
                    continue

                # Walk: try each parser-suggested relation in sibling order;
                # each may ground directly or via schema transitives.
                progressed = False
                for idx, target_relation in enumerate(remaining):
                    pick_key = (br.terminal, target_relation)
                    if pick_key in _pick_cache:
                        relation_candidates = _pick_cache[pick_key]
                    else:
                        relation_candidates = self._pick_relations(
                            br.terminal, target_relation, br
                        )
                        _pick_cache[pick_key] = relation_candidates
                    for relation in relation_candidates:
                        hits = self.store.set_valued_probe(
                            br.terminal, relation, threshold=self.threshold
                        )
                        if not hits:
                            continue
                        for obj, score in hits:
                            new_step = ProbeStep(
                                subject=br.terminal,
                                relation=relation,
                                object=obj,
                                score=score,
                            )
                            new_branch = ChainResult(
                                path=br.path + [new_step],
                                min_score=min(br.min_score, score),
                                terminal=obj,
                            )
                            if relation == target_relation:
                                # We consumed a parser-suggested relation.
                                # Only treat as a candidate answer once ALL
                                # suggested relations are consumed — otherwise
                                # intermediate hops tie with the final hop and
                                # trigger false ClarificationRequests.
                                next_remaining = remaining[:idx] + remaining[idx + 1:]
                                if next_remaining:
                                    next_states.append((new_branch, next_remaining))
                                else:
                                    completed.append(new_branch)
                            else:
                                # Schema-walk intermediate hop. Not yet an
                                # answer; keep extending with the same target.
                                next_states.append((new_branch, remaining))
                            progressed = True

                if not progressed and br.path:
                    # Cannot extend; current terminal is the best we have.
                    # Only counts if at least one suggested relation was
                    # already consumed somewhere on the path.
                    consumed = any(s.relation in suggested for s in br.path)
                    if consumed:
                        completed.append(br)

            # Prune by min_score.
            next_states.sort(key=lambda s: s[0].min_score, reverse=True)
            states = next_states[: self.beam]
        completed.sort(key=lambda b: (-b.min_score, b.hops))
        self.store.end_query()
        return completed

    # ------------------------------------------------------------------
    def _pick_relations(
        self,
        current_terminal: str,
        target_relation: str,
        branch: ChainResult,
    ) -> list[str]:
        """Decide which relation(s) to try this hop.

        1. If `target_relation` has any outgoing edges from `current_terminal`
           (per the fact_index), use it directly.
        2. Else, ask the schema for transitive paths from `current_type` ending
           in `target_relation`.
        3. Else, cosine-match `target_relation` against the relations actually
           available on `current_terminal` and use the top neighbours. This
           handles synonyms ("started"→"founded_by") without a hand table.
        4. Last resort: try the target_relation itself (probe will fail).
        """
        if (current_terminal, target_relation) in self.store.fact_index:
            return [target_relation]

        cur_type = self._type_of(current_terminal)
        paths = self.schema.transitive_paths(cur_type, target_relation, max_len=self.max_depth)
        first_hops: list[str] = []
        seen: set[str] = set()
        for path in paths:
            if not path:
                continue
            head = path[0]
            if head in seen:
                continue
            if branch.path and branch.path[-1].relation == head:
                continue
            seen.add(head)
            first_hops.append(head)
        if first_hops:
            return first_hops

        # Question-aware fallback (preferred): cosine the full question against
        # fact-sentences that emanate from the current node, take the top
        # relations. This lets MiniLM bridge synonyms ("started"≈"founded_by")
        # at sentence level — same approach n18 uses.
        if self.router is not None and self._current_question:
            hits = self.router.route_from_subjects(
                [current_terminal], self._current_question, top_k=3
            )
            ranked = list(dict.fromkeys(h.fact.relation for h in hits))
            if ranked:
                return ranked

        # Token-level cosine fallback (last resort): relations the current
        # node actually has, ranked by name similarity to target_relation.
        available = sorted({
            rel for (sk, rel) in self.store.fact_index.keys() if sk == current_terminal
        })
        if available and target_relation in self.store._symbols:
            target_vec = self.store.symbol(target_relation)
            avail_matrix = np.vstack([self.store.symbol(r) for r in available])
            scores = cosine_scores(target_vec, avail_matrix)
            order = np.argsort(scores)[::-1][:2]
            ranked = [available[int(i)] for i in order if scores[int(i)] > 0.3]
            if ranked:
                return ranked

        return [target_relation]

    def _type_of(self, terminal: str) -> str | None:
        try:
            return self.table.type_of(EntityId(terminal))
        except KeyError:
            return None

    # ------------------------------------------------------------------
    def _open_walk(self, root_eids: list[EntityId]) -> list[ChainResult]:
        """Fallback when the parser suggested no relations: enumerate one step
        of every relation observed on the subject."""
        out: list[ChainResult] = []
        for eid in root_eids:
            for (sk, rel), objs in self.store.fact_index.items():
                if sk != eid.eid:
                    continue
                for obj in objs:
                    step = ProbeStep(subject=sk, relation=rel, object=obj, score=1.0)
                    out.append(ChainResult(path=[step], min_score=1.0, terminal=obj))
        return out

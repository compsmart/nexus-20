"""Intent parser — surface-form extraction only, no chain planning.

Produces an `Intent` record from an NL question. Anchor-entity resolution and
relation-sequence planning are downstream concerns (disambiguator + tree walker).

Lexical / cosine matching against the relation vocabulary is the same shape as
nexus-19's parser, but everything that did benchmark-specific shortcutting
(`_plan_relations`, `_answer_reasoning`) is gone. The parser may suggest
relations in the wrong order or miss intermediate hops; the tree walker is
responsible for fixing that via schema-walk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np

from .encoder import TextEncoder, cosine_scores


def _norm(text: str) -> str:
    # Strip possessive 's / 's before lower-casing so "Iron Man's name" and
    # "iron man's name" both become "iron man name". This is generic English
    # surface processing, not a relation-synonym table.
    text = re.sub(r"[’']s\b", "", text)
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("_", " "))


def _phrase_pos(haystack: str, needle: str) -> int:
    if not needle:
        return -1
    match = re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack)
    return match.start() if match else -1


_TIME_PATTERNS = [
    (re.compile(r"\b(now|currently|current)\b"), "now"),
    (re.compile(r"\bin\s+(\d{4})\b"), "year"),
    (re.compile(r"\blast\s+year\b"), "last_year"),
    (re.compile(r"\bbefore\s+(\d{4})\b"), "before"),
    (re.compile(r"\bafter\s+(\d{4})\b"), "after"),
]

_CARDINALITY_HINTS = {
    "all": ["all", "every", "list", "what jobs", "what languages", "which jobs"],
    "any": ["any", "do they have", "did they ever"],
}


Cardinality = Literal["one", "all", "any"]


@dataclass
class Intent:
    subject_phrase: str
    relation_phrases: list[str]
    time_phrase: str | None = None
    cardinality: Cardinality = "one"
    raw_question: str = ""
    debug: dict = field(default_factory=dict)


class IntentParser:
    def __init__(
        self,
        relations: Sequence[str],
        encoder: TextEncoder | None = None,
        relation_aliases: Mapping[str, Sequence[str]] | None = None,
        router=None,  # optional FactRouter for sentence-level fallback
        raw_index=None,  # optional RawSentenceIndex for raw-MiniLM fallback
    ) -> None:
        self.relations = list(relations)
        self.encoder = encoder or TextEncoder(output_dim=2048)
        self.relation_aliases = self._build_relation_aliases(relation_aliases or {})
        self.router = router
        self.raw_index = raw_index
        if self.relations:
            self.encoder.fit(self.relations)
            self._rel_matrix = np.vstack([self.encoder.symbol(r) for r in self.relations])
        else:
            self._rel_matrix = np.zeros((0, 2048), dtype=np.float32)

    # ------------------------------------------------------------------
    def parse(self, question: str) -> Intent:
        q_norm = _norm(question)
        lexical = self._lexical_relations(q_norm)

        # Lexical-priority: trust surface-form matches when present; the tree
        # walker's schema-walk fallback handles implicit intermediate hops
        # (e.g. "What country is Spotify based in?" → schema chains
        # headquartered_in → located_in_country from a single lexical hit).
        # Adding cosine top-ups here pollutes the walker with sibling-relation
        # candidates that ground on unrelated facts and trigger false
        # ClarificationRequests.
        relations = list(lexical)

        # Fallback priority: raw MiniLM first (preserves paraphrase signal),
        # then HRR-encoded FactRouter, then token-level cosine.
        if not relations and self.raw_index is not None:
            hits = self.raw_index.route(question, top_k=3)
            relations = list(dict.fromkeys(h.fact.relation for h in hits))
        if not relations and self.router is not None:
            hits = self.router.route(question, top_k=3)
            relations = list(dict.fromkeys(h.fact.relation for h in hits))
        if not relations:
            relations = self._cosine_relations(question, top_k=2)

        subject_phrase = self._extract_subject(question, q_norm, relations)
        time_phrase = self._extract_time(q_norm)
        cardinality = self._extract_cardinality(q_norm)
        return Intent(
            subject_phrase=subject_phrase,
            relation_phrases=relations,
            time_phrase=time_phrase,
            cardinality=cardinality,
            raw_question=question,
            debug={"q_norm": q_norm, "lexical": lexical},
        )

    # ------------------------------------------------------------------
    def _extract_subject(self, question: str, q_norm: str, relations: list[str]) -> str:
        # Strip relation surface forms; what's left around named-entity tokens
        # is the subject phrase. The disambiguator will resolve to EIDs.
        masked = q_norm
        for relation in relations:
            for alias in self._aliases_for(relation):
                masked = masked.replace(alias, " ")

        # Drop obvious wh-words and articles.
        stop = {
            "what", "which", "who", "whom", "whose", "where", "when", "why",
            "how", "many", "the", "a", "an", "is", "are", "was", "were", "do",
            "does", "did", "have", "has", "had", "of", "in", "on", "at", "by",
            "for", "to", "from", "with", "as", "and", "or", "now", "currently",
            "current", "any", "all", "every", "list", "based", "named",
        }
        tokens = [t for t in masked.split() if t and t not in stop]
        return " ".join(tokens).strip() or _norm(question)

    def _lexical_relations(self, q_norm: str) -> list[str]:
        hits: list[tuple[int, str]] = []
        for relation in self.relations:
            for alias in self._aliases_for(relation):
                pos = _phrase_pos(q_norm, alias)
                if pos >= 0:
                    hits.append((pos, relation))
                    break
        # In the order the surface forms appear.
        seen: set[str] = set()
        ordered: list[str] = []
        for _, r in sorted(hits, key=lambda item: item[0]):
            if r not in seen:
                seen.add(r)
                ordered.append(r)
        return ordered

    def _blended_relations(
        self, question: str, q_norm: str, lexical: list[str], top_k: int = 3
    ) -> list[str]:
        """Combine lexical presence with cosine similarity.

        Lexical matches get a +1.0 bonus so they always rank above cosine-only
        candidates, but cosine scores pull in intermediate relations that the
        question implies without naming directly.
        """
        if not self.relations:
            return lexical

        q_vec = self.encoder.symbol(question)
        cos_scores = cosine_scores(q_vec, self._rel_matrix)

        lexical_set = set(lexical)
        combined: list[tuple[float, str]] = []
        for i, rel in enumerate(self.relations):
            score = float(cos_scores[i])
            if score < 0.05:
                continue
            if rel in lexical_set:
                score += 1.0  # boost lexically matched relations
            combined.append((score, rel))

        combined.sort(key=lambda x: x[0], reverse=True)
        seen: set[str] = set()
        result: list[str] = []
        for _, rel in combined[:top_k]:
            if rel not in seen:
                seen.add(rel)
                result.append(rel)
        return result

    def _cosine_relations(self, question: str, top_k: int = 2) -> list[str]:
        if not self.relations:
            return []
        q_vec = self.encoder.symbol(question)
        scores = cosine_scores(q_vec, self._rel_matrix)
        order = np.argsort(scores)[::-1][:top_k]
        return [self.relations[int(i)] for i in order if scores[int(i)] > 0.05]

    def _extract_time(self, q_norm: str) -> str | None:
        for pat, kind in _TIME_PATTERNS:
            m = pat.search(q_norm)
            if not m:
                continue
            if kind == "year":
                return f"year:{m.group(1)}"
            if kind == "before":
                return f"before:{m.group(1)}"
            if kind == "after":
                return f"after:{m.group(1)}"
            return kind
        return None

    def _extract_cardinality(self, q_norm: str) -> Cardinality:
        for kind, cues in _CARDINALITY_HINTS.items():
            for cue in cues:
                if cue in q_norm:
                    return kind  # type: ignore[return-value]
        return "one"

    # ------------------------------------------------------------------
    def _aliases_for(self, relation: str) -> set[str]:
        return self.relation_aliases.get(relation, {_norm(relation), _norm(relation.replace("_", " "))})

    def _build_relation_aliases(
        self, extra: Mapping[str, Sequence[str]]
    ) -> dict[str, set[str]]:
        # Aliases derived from the predicate name itself. Token-level
        # aliases ("founded" for "founded_by") create lexical ambiguity with
        # other predicates that share tokens ("founded_in_year") — but
        # excluding them costs more than it saves on the bench. The pipeline
        # uses the FactRouter to break ties by question-vs-fact-sentence
        # cosine, so over-matching at the parser is acceptable.
        out: dict[str, set[str]] = {}
        for relation in self.relations:
            surfaces = {_norm(relation).strip(), _norm(relation.replace("_", " ")).strip()}
            for part in _norm(relation.replace("_", " ")).split():
                if len(part) > 3:
                    surfaces.add(part)
            surfaces.update(_norm(a).strip() for a in extra.get(relation, []))
            out[relation] = {s for s in surfaces if s}
        return out

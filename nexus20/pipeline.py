"""NEXUS-20 pipeline: parser → disambiguator → tree walker → answer.

The pipeline is the orchestrator. It returns an Answer / AnswerSet /
ClarificationRequest discriminated union; bench adapters flatten that to a
single string for the existing leaderboard while preserving the structured
output in `raw=` for inspection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence, Union

from .disambiguator import Disambiguator
from .hrr_store import HRRStore, ProbeStep
from .ids import EntityId, EntityTable
from .intent_parser import Intent, IntentParser
from .reader import ExtractiveReader
from .router import FactRouter
from .schema import (
    Answer,
    AnswerSet,
    ClarificationRequest,
    Provenance,
    RelationSchema,
)
from .tree_walker import ChainResult, TreeWalker


PipelineOutput = Union[Answer, AnswerSet, ClarificationRequest]


@dataclass
class Nexus20Pipeline:
    store: HRRStore
    parser: IntentParser
    table: EntityTable
    schema: RelationSchema
    walker: TreeWalker
    router: FactRouter | None = None
    reader: object | None = None  # ExtractiveReader or SLM shim with .answer()
    abstain_threshold: float = 0.0
    use_reader_for_collapse: bool = True

    @classmethod
    def build(
        cls,
        store: HRRStore,
        table: EntityTable,
        schema: RelationSchema,
        *,
        reader: object | None = None,
        max_depth: int = 4,
        beam: int = 4,
        threshold: Optional[float] = None,
    ) -> "Nexus20Pipeline":
        router = FactRouter(store=store, table=table, encoder=store.encoder)
        parser = IntentParser(
            relations=store.relations, encoder=store.encoder, router=router
        )
        walker = TreeWalker(
            store=store,
            schema=schema,
            table=table,
            max_depth=max_depth,
            beam=beam,
            threshold=threshold,
            router=router,
        )
        return cls(
            store=store,
            parser=parser,
            table=table,
            schema=schema,
            walker=walker,
            router=router,
            reader=reader or ExtractiveReader(),
        )

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        context: Mapping[str, object] | None = None,
    ) -> PipelineOutput:
        intent = self.parser.parse(question)
        disambig = Disambiguator(self.table, encoder=self.store.encoder)
        d = disambig.resolve(intent.subject_phrase, context=context)
        if not d.candidates:
            return Answer.empty(reason="unknown_subject")
        if d.ambiguous and intent.cardinality == "one":
            return ClarificationRequest.entity(
                [(self.table.label(eid), conf) for eid, conf in d.candidates],
                surface=intent.subject_phrase,
            )

        roots = [eid for eid, _ in d.candidates]
        chains = self.walker.walk(intent, roots)

        if not chains:
            return Answer.empty(reason="not_found")

        # Collapse terminals across branches.
        terminals: dict[str, float] = {}
        provenance_by_terminal: dict[str, list[Provenance]] = {}
        chain_by_terminal: dict[str, list[dict]] = {}
        for ch in chains:
            t = ch.terminal
            if t is None:
                continue
            score = float(ch.min_score)
            if score < self.abstain_threshold:
                continue
            if t not in terminals or score > terminals[t]:
                terminals[t] = score
                provenance_by_terminal[t] = [Provenance(confidence=score)]
                chain_by_terminal[t] = [asdict(s) for s in ch.path]

        if not terminals:
            return Answer.empty(reason="below_threshold")

        # Tie-break by sentence-cosine: when multiple terminals share the
        # same min_score (typically 1.0 from direct fact_index hits), rank
        # them by question-vs-fact-sentence similarity. This handles cases
        # like "Who is the founder of Microsoft?" where lexical match
        # produced both founded_by AND founded_in_year as candidates and
        # both ground at score 1.0 — sentence cosine picks founded_by.
        if self.router is not None and len(terminals) > 1:
            tops = max(terminals.values())
            tied = [t for t, s in terminals.items() if abs(s - tops) <= 1e-6]
            if len(tied) > 1:
                rerank_scores: dict[str, float] = {}
                for t in tied:
                    chain = chain_by_terminal[t]
                    if not chain:
                        rerank_scores[t] = 0.0
                        continue
                    last = chain[-1]
                    sk = chain[0].get("subject", "") if chain else ""
                    # Use the subject of the *first* hop and the relation of
                    # the *last* hop — that's the (s,p,o) the question is
                    # ultimately asking about.
                    rel = last.get("relation", "")
                    obj = last.get("object", "")
                    sentence = f"{self._render(sk)} {rel.replace('_', ' ')} {self._render(obj)}"
                    q_vec = self.router.encoder.encode([intent.raw_question])[0]
                    s_vec = self.router.encoder.encode([sentence])[0]
                    import numpy as np
                    qn = float(np.linalg.norm(q_vec))
                    sn = float(np.linalg.norm(s_vec))
                    rerank_scores[t] = float(q_vec @ s_vec / max(qn * sn, 1e-12))
                # Boost terminals by their sentence cosine (small weight so
                # we don't override well-grounded chains).
                for t, bonus in rerank_scores.items():
                    terminals[t] = terminals[t] + 0.2 * bonus

        # Cardinality-driven response shape.
        if intent.cardinality in ("all", "any"):
            ranked = sorted(terminals.items(), key=lambda kv: kv[1], reverse=True)
            return AnswerSet(
                answers=[(self._render(t), c) for t, c in ranked],
                provenance=[provenance_by_terminal[t] for t, _ in ranked],
                chains=[chain_by_terminal[t] for t, _ in ranked],
            )

        # cardinality == "one"
        if len(terminals) > 1:
            top_score = max(terminals.values())
            tied = {t: s for t, s in terminals.items() if abs(s - top_score) <= 0.05}
            if len(tied) > 1:
                return ClarificationRequest.relation_value(
                    {self._render(t): s for t, s in tied.items()},
                    intent.raw_question,
                )
        # Single best answer.
        best_terminal, best_score = max(terminals.items(), key=lambda kv: kv[1])
        return Answer(
            value=self._render(best_terminal),
            confidence=best_score,
            provenance=provenance_by_terminal[best_terminal],
            chain=chain_by_terminal[best_terminal],
        )

    # ------------------------------------------------------------------
    def _render(self, terminal: str) -> str:
        try:
            return self.table.label(EntityId(terminal))
        except KeyError:
            return terminal

"""NEXUS-20 pipeline: parser → disambiguator → tree walker → answer.

The pipeline is the orchestrator. It returns an Answer / AnswerSet /
ClarificationRequest discriminated union; bench adapters flatten that to a
single string for the existing leaderboard while preserving the structured
output in `raw=` for inspection.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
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

_PRONOUNS = re.compile(
    r"^(they|them|their|it|its|there|he|him|his|she|her|hers|the company|the city|the country|the person)$",
    re.IGNORECASE,
)


@dataclass
class ConversationContext:
    """State carried across turns in a multi-turn session."""
    previous_subject_eid: str | None = None
    previous_answer: str | None = None
    turn: int = 0

    def update(self, subject_eid: str | None, answer: str | None) -> None:
        self.previous_subject_eid = subject_eid
        self.previous_answer = answer
        self.turn += 1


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
    # Cached disambiguator. Rebuilding it on every ask() encodes every entity
    # label via MiniLM (~3.7s on a 1651-entity corpus); cache + invalidate
    # when the entity table grows.
    _disambig: Disambiguator | None = field(default=None, init=False, repr=False)
    _disambig_table_size: int = field(default=-1, init=False, repr=False)

    def _get_disambig(self) -> Disambiguator:
        size = len(self.table.all_eids())
        if self._disambig is None or size != self._disambig_table_size:
            self._disambig = Disambiguator(self.table, encoder=self.store.encoder)
            self._disambig_table_size = size
        return self._disambig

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
        conversation: ConversationContext | None = None,
        episode: "EpisodeBuffer | None" = None,
    ) -> PipelineOutput:
        intent = self.parser.parse(question)

        # Anaphora resolution path (W3): rich focus stack on EpisodeBuffer
        # supersedes the legacy single-slot ConversationContext when both
        # are passed.
        from .episode import EpisodeBuffer, is_pronominal  # local to avoid cycles
        forced_eid_str: str | None = None

        if episode is not None and is_pronominal(intent.subject_phrase):
            # Get type hints from the relations the parser suggested
            allowed_types: list[str] = []
            for rel in intent.relation_phrases:
                # RelationSchema stores predicates by subject_type; collect
                # types that own any of these relations.
                for st, preds in self.schema.predicates_by_type.items():
                    if rel in preds and st:
                        allowed_types.append(st)
            cands = episode.candidates_for(intent.subject_phrase,
                                           allowed_types=allowed_types or None)
            if cands:
                forced_eid_str = cands[0].eid

        # Legacy single-slot context (ConversationContext) fallback
        if forced_eid_str is None:
            prev_eid = conversation.previous_subject_eid if conversation is not None else None
            use_prev = False
            if prev_eid is not None:
                tokens = intent.subject_phrase.strip().split()
                is_empty = not tokens
                is_pronoun = len(tokens) <= 2 and all(_PRONOUNS.match(t) for t in tokens)
                use_prev = is_empty or is_pronoun
            if use_prev:
                forced_eid_str = str(prev_eid)

        if forced_eid_str is not None:
            forced_eid = EntityId(forced_eid_str)
            roots = [forced_eid]
            resolved_subject_eid: str | None = forced_eid.eid
        else:
            disambig = self._get_disambig()
            d = disambig.resolve(intent.subject_phrase, context=context)
            if not d.candidates:
                return Answer.empty(reason="unknown_subject")
            if d.ambiguous and intent.cardinality == "one":
                return ClarificationRequest.entity(
                    [(self.table.label(eid), conf) for eid, conf in d.candidates],
                    surface=intent.subject_phrase,
                )
            roots = [eid for eid, _ in d.candidates]
            resolved_subject_eid = roots[0].eid if roots else None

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

        def _record_episode(answer_eid: str | None, answer_label: str | None) -> None:
            if episode is None:
                return
            if resolved_subject_eid:
                try:
                    stype = self.table.type_of(EntityId(resolved_subject_eid))
                except Exception:
                    stype = None
                episode.push_subject(resolved_subject_eid,
                                     self._render(resolved_subject_eid), stype)
            if answer_eid and answer_eid in [e.eid for e in self.table.all_eids()]:
                try:
                    atype = self.table.type_of(EntityId(answer_eid))
                except Exception:
                    atype = None
                episode.push_answer(answer_eid, answer_label or answer_eid, atype)
            episode.commit_turn(question, answer_label or "")

        # Cardinality-driven response shape.
        if intent.cardinality in ("all", "any"):
            ranked = sorted(terminals.items(), key=lambda kv: kv[1], reverse=True)
            out: PipelineOutput = AnswerSet(
                answers=[(self._render(t), c) for t, c in ranked],
                provenance=[provenance_by_terminal[t] for t, _ in ranked],
                chains=[chain_by_terminal[t] for t, _ in ranked],
            )
            best_t = ranked[0][0] if ranked else None
            best_label = self._render(best_t) if best_t else None
            if conversation is not None:
                conversation.update(resolved_subject_eid, best_label)
            _record_episode(best_t, best_label)
            return out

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
        best_label = self._render(best_terminal)
        if conversation is not None:
            conversation.update(resolved_subject_eid, best_label)
        _record_episode(best_terminal, best_label)
        return Answer(
            value=best_label,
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

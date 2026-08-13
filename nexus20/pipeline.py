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
from .hrr_store import HRRStore, ProbeStep, _key
from .ids import EntityId, EntityTable
from .intent_parser import Intent, IntentParser
from .reader import ExtractiveReader


def _default_reader():
    """Gemini when a key is configured, otherwise the extractive baseline."""
    try:
        from .gemini_backend import make_reader
        return make_reader()
    except Exception:
        return ExtractiveReader()
from .router import FactRouter, RawSentenceIndex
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
    raw_index: RawSentenceIndex | None = None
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
        raw_index = RawSentenceIndex(store=store, table=table, encoder=store.encoder)
        parser = IntentParser(
            relations=store.relations, encoder=store.encoder, router=router,
            raw_index=raw_index,
        )
        walker = TreeWalker(
            store=store,
            schema=schema,
            table=table,
            max_depth=max_depth,
            beam=beam,
            threshold=threshold,
            router=router,
            raw_index=raw_index,
        )
        return cls(
            store=store,
            parser=parser,
            table=table,
            schema=schema,
            walker=walker,
            router=router,
            raw_index=raw_index,
            # Resolved from NEXUS20_READER: "gemini" (hosted, default when an
            # API key is present) or "extractive" (tail of the walked chain).
            reader=reader or _default_reader(),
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
            # Sentence-mode fallback: when Disambiguator fails entirely, use
            # raw MiniLM to recover subject+relation jointly from top fact hit.
            # Only accept high-confidence matches AND require token overlap
            # between the recovered subject and the question — without this
            # guard, off-topic questions ("What is the capital of Atlantis?")
            # get hijacked to the closest-cosine entity in the store
            # (cairo / paris / etc.) and the walker happily grounds the wrong
            # chain. Same overlap heuristic as ``_sentence_fallback``.
            if not d.candidates and self.raw_index is not None:
                hits = self.raw_index.route(question, top_k=3, threshold=0.5)
                if hits:
                    import re as _re
                    q_tokens = {t for t in _re.findall(r"[a-z0-9]+", question.lower())
                                if len(t) >= 3}

                    def _overlaps(text: str) -> bool:
                        tokens = {t for t in _re.findall(r"[a-z0-9]+", text.lower())
                                  if len(t) >= 3}
                        return bool(q_tokens & tokens)

                    chosen_hit = None
                    for h in hits:
                        sk = _key(h.fact.subject)
                        try:
                            label = self.table.label(EntityId(sk))
                        except Exception:
                            label = sk
                        if _overlaps(label):
                            chosen_hit = h
                            break
                    if chosen_hit is not None:
                        try:
                            forced_eid = EntityId(_key(chosen_hit.fact.subject))
                            recovered = list(dict.fromkeys(
                                h.fact.relation for h in hits
                            ))
                            if recovered and not intent.relation_phrases:
                                intent.relation_phrases.extend(recovered)
                            roots = [forced_eid]
                            resolved_subject_eid = forced_eid.eid
                            d = None
                        except Exception:
                            d = disambig.resolve(intent.subject_phrase, context=context)
            if d is not None:
                if not d.candidates:
                    return self._sentence_fallback(question, reason="unknown_subject")
                if d.ambiguous and intent.cardinality == "one":
                    return ClarificationRequest.entity(
                        [(self.table.label(eid), conf) for eid, conf in d.candidates],
                        surface=intent.subject_phrase,
                    )
                roots = [eid for eid, _ in d.candidates]
                resolved_subject_eid = roots[0].eid if roots else None
                # Track top disambig confidence; the fallback uses this to
                # decide whether to trust the subject restriction.
                top_subject_conf = float(d.candidates[0][1]) if d.candidates else 0.0
            else:
                top_subject_conf = 1.0  # came in via raw_index forced_eid

        chains = self.walker.walk(intent, roots)

        if not chains:
            # Only restrict the cosine fallback to the resolved subject when
            # disambig was confident. Low-conf subjects (~0.6 from cosine
            # fuzzy match) are often wrong — searching globally then beats
            # filtering to the wrong entity's facts.
            confident = locals().get("top_subject_conf", 1.0) >= 0.8
            return self._sentence_fallback(
                question, reason="not_found",
                subject_eids=[r.eid for r in roots] if (roots and confident) else None,
            )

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
            confident = locals().get("top_subject_conf", 1.0) >= 0.8
            return self._sentence_fallback(
                question, reason="below_threshold",
                subject_eids=[r.eid for r in roots] if (roots and confident) else None,
            )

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
    # Sentence-cosine fallback. When the symbolic path can't resolve the
    # question (parser couldn't ground a relation, walker found no chain,
    # disambiguator missed the subject), embed the question and return the
    # top-scoring fact-as-sentence — same machinery the FactRouter and
    # RawSentenceIndex already maintain. This gives nexus-20 nexus-18-quality
    # 1-hop fallback without compromising its multi-hop primacy: symbolic
    # always wins when it has an answer; sentence cosine only fires when it
    # doesn't.
    #
    # Threshold guards against returning unrelated facts when the question
    # genuinely has no answer. Default 0.5 matches the existing parser-side
    # raw_index fallback. Confidence is reported as the cosine score so
    # callers can see this is weaker than a walker-grounded answer.
    # Cosine threshold: must clear this for any fallback hit to be returned.
    # Set conservatively — a weak topical match below 0.7 is rarely an answer
    # to the actual question.
    SENTENCE_FALLBACK_THRESHOLD: float = 0.7

    def _sentence_fallback(self, question: str, *, reason: str,
                            subject_eids: list[str] | None = None
                            ) -> "PipelineOutput":
        """Cosine-rank fact sentences against the question, return the best.

        Two guards prevent off-topic false positives without resorting to
        synonym tables:

        1. Cosine threshold (``SENTENCE_FALLBACK_THRESHOLD``).
        2. Question-overlap check: the top hit's subject (or relation) must
           share at least one alphanumeric token with the question. If you
           asked about Iron Man and the hit is about someone else, reject.

        ``subject_eids``: when the symbolic path resolved a subject confidently
        but the walker couldn't ground a chain, restrict the search to that
        subject's facts. Otherwise search all facts.
        """
        index = self.raw_index if self.raw_index is not None else self.router
        if index is None:
            return Answer.empty(reason=reason)

        # Pull top-3 so we can scan past a single off-topic high scorer.
        if subject_eids:
            hits = index.route_from_subjects(
                subject_eids, question, top_k=3,
                threshold=self.SENTENCE_FALLBACK_THRESHOLD,
            )
        else:
            hits = index.route(
                question, top_k=3,
                threshold=self.SENTENCE_FALLBACK_THRESHOLD,
            )
        if not hits:
            return Answer.empty(reason=reason)

        # Question token set for overlap check. We use raw alphanumeric tokens
        # of length >= 3 to skip stopwords without curating a list.
        q_tokens = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3}

        def _overlaps(text: str) -> bool:
            tokens = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}
            return bool(q_tokens & tokens)

        # When the disambiguator handed us a subject we should trust it.
        # Otherwise the answer must be about a subject the question
        # actually mentions — relation-only or object-only overlaps are
        # not enough (they let off-topic abstain queries pass through:
        # "capital of Atlantis" matches relation "capital_of" without ever
        # mentioning a real entity).
        trusted_subjects = set(subject_eids or [])

        for hit in hits:
            subj = hit.fact.subject
            subj_str = subj.eid if isinstance(subj, EntityId) else str(subj)
            try:
                subj_label = self.table.label(EntityId(subj_str))
            except (KeyError, Exception):
                subj_label = subj_str
            if subj_str in trusted_subjects:
                accept = True  # disambig was confident
            else:
                accept = _overlaps(subj_label)
            if not accept:
                continue
            obj = hit.fact.object
            obj_str = obj.eid if isinstance(obj, EntityId) else str(obj)
            return Answer(
                value=self._render(obj_str),
                confidence=float(hit.score),
                provenance=[Provenance(confidence=float(hit.score))],
                chain=[{
                    "subject": subj_str,
                    "relation": hit.fact.relation,
                    "object": obj_str,
                }],
                reason=f"sentence_fallback({reason})",
            )
        return Answer.empty(reason=reason)

    # ------------------------------------------------------------------
    def _render(self, terminal: str) -> str:
        try:
            return self.table.label(EntityId(terminal))
        except KeyError:
            return terminal

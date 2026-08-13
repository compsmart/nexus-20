"""NEXUS-20 web server — stdlib HTTPServer, no external dependencies beyond
the existing nexus-20 stack (numpy, sentence-transformers).

API endpoints:
  GET  /                          — serves index.html
  GET  /static/<path>             — static files
  GET  /api/status                — system stats + settings
  GET  /api/entities              — all registered entities
  GET  /api/facts                 — all facts with labels
  POST /api/entities              — register a new entity
  POST /api/facts                 — add a fact
  POST /api/query                 — ask a question + return full pipeline trace
  POST /api/probe                 — raw HRR set-valued probe
  POST /api/settings              — patch settings
  POST /api/ingest/text           — 2-pass Gemini extract + ingest
  POST /api/ingest/text/preview          — 2-pass Gemini extract preview (no write)
  POST /api/ingest/text/preview/stream  — streaming SSE extract preview
  POST /api/ingest/url            — fetch URL / Wikipedia + extract + ingest
  POST /api/ingest/url/preview    — fetch + extract preview (no write)

Run:
  python -m nexus20.web
  python -m nexus20.web --port 8768
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Union

from urllib.parse import parse_qs, urlparse

import numpy as np

from nexus20.disambiguator import Disambiguator
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.pipeline import Nexus20Pipeline
from nexus20.schema import RelationSchema


STATIC_DIR = Path(__file__).with_name("web_static")
NEURAL_DIR = STATIC_DIR / "neural"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "nexus20" / "data"
DEFAULT_STORE_PATH = DEFAULT_DATA_DIR / "store.json"
DEFAULT_TABLE_PATH = DEFAULT_DATA_DIR / "table.json"


# ── JSON serialiser ──────────────────────────────────────────────────────────

def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if hasattr(value, "__dataclass_fields__"):
        return _to_jsonable(asdict(value))
    if hasattr(value, "__dict__"):
        return _to_jsonable(value.__dict__)
    return str(value)


# ── persistence helpers ───────────────────────────────────────────────────────

def _save_facts(facts: list[Fact], path: Path) -> None:
    rows = []
    for f in facts:
        sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
        ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
        rows.append({
            "subject": sk,
            "relation": f.relation,
            "object": ok,
            "object_is_entity": isinstance(f.object, EntityId),
        })
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _load_facts(path: Path) -> list[Fact]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    facts: list[Fact] = []
    for r in rows:
        subject = EntityId(r["subject"])
        obj: Union[EntityId, str] = (
            EntityId(r["object"]) if r.get("object_is_entity") else str(r["object"])
        )
        facts.append(Fact(subject=subject, relation=r["relation"], object=obj))
    return facts


def _infer_schema(table: EntityTable, facts: list[Fact]) -> RelationSchema:
    schema = RelationSchema()
    for f in facts:
        sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
        subj_type: Optional[str] = None
        obj_type: Optional[str] = None
        try:
            subj_type = table.type_of(EntityId(sk))
        except KeyError:
            pass
        if isinstance(f.object, EntityId):
            try:
                obj_type = table.type_of(f.object)
            except KeyError:
                pass
        schema.observe(subj_type, f.relation, obj_type)
    return schema


# ── state ─────────────────────────────────────────────────────────────────────

class WebState:
    def __init__(
        self,
        store: HRRStore,
        table: EntityTable,
        schema: RelationSchema,
        store_path: Path,
        table_path: Path,
        *,
        beam: int = 4,
        max_depth: int = 4,
        probe_threshold: float = 0.15,
        abstain_threshold: float = 0.0,
    ) -> None:
        self.store = store
        self.table = table
        self.schema = schema
        self.store_path = store_path
        self.table_path = table_path
        self.settings = {
            "beam": int(beam),
            "max_depth": int(max_depth),
            "probe_threshold": float(probe_threshold),
            "abstain_threshold": float(abstain_threshold),
        }
        self._pipeline: Optional[Nexus20Pipeline] = None
        self._last_updated: float = time.time()
        # W2: per-session episode buffers for /api/chat
        from nexus20.episode import EpisodeBuffer  # local to avoid cycles at import
        self._sessions: dict[str, EpisodeBuffer] = {}
        self._build_pipeline()

    def _get_session(self, session_id: str | None):
        from nexus20.episode import EpisodeBuffer
        sid = session_id or "default"
        if sid not in self._sessions:
            self._sessions[sid] = EpisodeBuffer(session_id=sid)
        return self._sessions[sid]

    def _get_event_log(self):
        """Lazy-init the EventLog. Path: data/events.jsonl."""
        if not hasattr(self, "_event_log"):
            from nexus20.events import EventLog
            ev_path = self.store_path.parent / "events.jsonl"
            self._event_log = EventLog(ev_path)
        return self._event_log

    def _build_pipeline(self) -> None:
        thr = self.settings["probe_threshold"] if self.settings["probe_threshold"] > 0 else None
        self._pipeline = Nexus20Pipeline.build(
            self.store, self.table, self.schema,
            beam=self.settings["beam"],
            max_depth=self.settings["max_depth"],
            threshold=thr,
        )
        self._pipeline.abstain_threshold = self.settings["abstain_threshold"]

    @property
    def pipeline(self) -> Nexus20Pipeline:
        if self._pipeline is None:
            self._build_pipeline()
        return self._pipeline  # type: ignore[return-value]

    # ── reads ─────────────────────────────────────────────────────────────

    def status(self) -> dict:
        import os
        return {
            "n_entities": len(self.table),
            "n_facts": len(self.store.facts),
            "n_relations": len(self.store.relations),
            "embedding_dim": self.store.dim,
            "last_updated": self._last_updated,
            "google_api_key": bool(os.environ.get("GOOGLE_API_KEY", "")),
            "settings": dict(self.settings),
        }

    def entities(self) -> dict:
        out = []
        for eid in self.table.all_eids():
            out.append({
                "eid": eid.eid,
                "label": self.table.label(eid),
                "type": self.table.type_of(eid) or "",
                "aliases": sorted(self.table.aliases_of(eid)),
            })
        return {"total": len(out), "entities": out}

    def facts(self) -> dict:
        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        out = []
        for f in self.store.facts:
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
            out.append({
                "subject_eid": sk,
                "subject_label": _label(sk),
                "relation": f.relation,
                "object_eid": ok,
                "object_label": _label(ok),
                "object_is_entity": isinstance(f.object, EntityId),
            })
        return {"total": len(out), "facts": out}

    # ── writes ────────────────────────────────────────────────────────────

    def add_entity(self, payload: dict) -> dict:
        canonical = str(payload.get("canonical") or "").strip()
        if not canonical:
            raise ValueError("canonical name is required")
        entity_type = str(payload.get("type") or "").strip() or None
        aliases_raw = payload.get("aliases") or []
        if isinstance(aliases_raw, str):
            aliases_raw = [a.strip() for a in aliases_raw.split(",") if a.strip()]
        context_raw = payload.get("context") or {}

        eid = self.table.add(
            canonical, type=entity_type, aliases=aliases_raw, context=context_raw
        )
        self._mark_dirty()
        return {
            "eid": eid.eid,
            "label": canonical,
            "type": entity_type,
            "n_entities": len(self.table),
            "status": "added",
        }

    def add_fact(self, payload: dict) -> dict:
        subject_eid = str(payload.get("subject_eid") or "").strip()
        relation = str(payload.get("relation") or "").strip()
        obj_value = str(payload.get("object") or "").strip()
        obj_is_entity = bool(payload.get("object_is_entity", False))

        if not (subject_eid and relation and obj_value):
            raise ValueError("subject_eid, relation, and object are required")

        subj = EntityId(subject_eid)
        if subj not in self.table:
            raise ValueError(f"unknown entity: {subject_eid}")

        if obj_is_entity:
            obj: Union[EntityId, str] = EntityId(obj_value)
            if EntityId(obj_value) not in self.table:
                raise ValueError(f"unknown entity: {obj_value}")
        else:
            obj = obj_value

        fact = Fact(subject=subj, relation=relation, object=obj)

        # Update schema
        subj_type = self.table.type_of(subj)
        obj_type: Optional[str] = None
        if obj_is_entity:
            try:
                obj_type = self.table.type_of(EntityId(obj_value))
            except KeyError:
                pass
        self.schema.observe(subj_type, relation, obj_type)

        # Rebuild store with extended fact list
        self.store.build(list(self.store.facts) + [fact])
        if self._pipeline and self._pipeline.router:
            self._pipeline.router.refresh()
            self._pipeline.parser.relations = list(self.store.relations)

        self._mark_dirty()
        return {
            "fact": {
                "subject_eid": subject_eid,
                "subject_label": self.table.label(subj),
                "relation": relation,
                "object": obj_value,
                "object_is_entity": obj_is_entity,
            },
            "n_facts": len(self.store.facts),
            "status": "added",
        }

    # ── query + trace ─────────────────────────────────────────────────────

    def query_with_trace(self, payload: dict) -> dict:
        question = str(payload.get("question") or "").strip()
        if not question:
            raise ValueError("question is required")
        if not self.store.facts:
            raise ValueError("store is empty — add some entities and facts first")

        t0 = time.time()
        pipe = self.pipeline

        # ── stage 1: intent ──────────────────────────────────────────────
        t1 = time.time()
        intent = pipe.parser.parse(question)
        t_intent = (time.time() - t1) * 1000

        intent_dict = {
            "subject_phrase": intent.subject_phrase,
            "relation_phrases": intent.relation_phrases,
            "cardinality": intent.cardinality,
            "time_phrase": intent.time_phrase,
            "debug": intent.debug,
        }

        # ── stage 2: disambiguate ────────────────────────────────────────
        t2 = time.time()
        disambig = Disambiguator(self.table, encoder=self.store.encoder)
        d = disambig.resolve(intent.subject_phrase)
        t_disambig = (time.time() - t2) * 1000

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        disambig_dict = {
            "surface": intent.subject_phrase,
            "candidates": [
                {
                    "eid": eid.eid,
                    "label": self.table.label(eid),
                    "type": self.table.type_of(eid) or "",
                    "score": float(score),
                }
                for eid, score in d.candidates
            ],
            "ambiguous": d.ambiguous,
        }

        def _early(type_: str, answer: dict, reason: str) -> dict:
            return {
                "type": type_,
                "answer": answer,
                "trace": {
                    "intent": intent_dict,
                    "disambiguation": disambig_dict,
                    "chains": [],
                    "collapse": {"n_chains": 0, "n_terminals": 0, "reason": reason},
                },
                "latencies_ms": {
                    "intent_ms": round(t_intent, 2),
                    "disambig_ms": round(t_disambig, 2),
                    "walk_ms": 0.0,
                    "total_ms": round((time.time() - t0) * 1000, 2),
                },
            }

        if not d.candidates:
            return _early("Answer", {"value": None, "confidence": 0.0, "reason": "unknown_subject"}, "unknown_subject")

        if d.ambiguous and intent.cardinality == "one":
            opts = [{"value": self.table.label(eid), "confidence": float(s)} for eid, s in d.candidates]
            rendered = ", ".join(o["value"] for o in opts)
            return _early(
                "ClarificationRequest",
                {
                    "reason": "ambiguous_entity",
                    "question": f"Multiple entities match '{intent.subject_phrase}': {rendered}. Which did you mean?",
                    "options": opts,
                },
                "ambiguous_entity",
            )

        # ── stage 3: tree walk ───────────────────────────────────────────
        t3 = time.time()
        roots = [eid for eid, _ in d.candidates]
        chains = pipe.walker.walk(intent, roots)
        t_walk = (time.time() - t3) * 1000

        # Collapse first (need selected info before building chains_dict)
        terminals: dict[str, float] = {}
        chain_idx_by_terminal: dict[str, int] = {}
        for ci, ch in enumerate(chains):
            t = ch.terminal
            if t is None:
                continue
            score = float(ch.min_score)
            if score < pipe.abstain_threshold:
                continue
            if t not in terminals or score > terminals[t]:
                terminals[t] = score
                chain_idx_by_terminal[t] = ci

        selected_chain_indices = set(chain_idx_by_terminal.values())

        chains_dict = []
        for ci, ch in enumerate(chains):
            path_list = []
            for step in ch.path:
                path_list.append({
                    "subject": step.subject,
                    "subject_label": _label(step.subject),
                    "relation": step.relation,
                    "object": step.object or "",
                    "object_label": _label(step.object) if step.object else "",
                    "score": float(step.score),
                    "hit_type": "direct" if abs(step.score - 1.0) < 1e-6 else "algebraic",
                })
            chains_dict.append({
                "root": ch.path[0].subject if ch.path else (roots[0].eid if roots else ""),
                "root_label": _label(ch.path[0].subject if ch.path else (roots[0].eid if roots else "")),
                "path": path_list,
                "min_score": float(ch.min_score),
                "terminal": ch.terminal or "",
                "terminal_label": _label(ch.terminal) if ch.terminal else "",
                "selected": ci in selected_chain_indices,
            })

        collapse_dict = {
            "n_chains": len(chains),
            "n_terminals": len(terminals),
            "terminals": [
                {"value": _label(t), "eid": t, "score": float(s)}
                for t, s in sorted(terminals.items(), key=lambda kv: -kv[1])
            ],
            "reason": None if terminals else "not_found",
        }

        trace = {
            "intent": intent_dict,
            "disambiguation": disambig_dict,
            "chains": chains_dict,
            "collapse": collapse_dict,
        }
        latencies = {
            "intent_ms": round(t_intent, 2),
            "disambig_ms": round(t_disambig, 2),
            "walk_ms": round(t_walk, 2),
            "total_ms": round((time.time() - t0) * 1000, 2),
        }

        if not terminals:
            return {"type": "Answer", "answer": {"value": None, "confidence": 0.0, "reason": "not_found"}, "trace": trace, "latencies_ms": latencies}

        if intent.cardinality in ("all", "any"):
            ranked = sorted(terminals.items(), key=lambda kv: -kv[1])
            return {
                "type": "AnswerSet",
                "answer": {"answers": [{"value": _label(t), "confidence": float(s)} for t, s in ranked]},
                "trace": trace,
                "latencies_ms": latencies,
            }

        if len(terminals) > 1:
            top_score = max(terminals.values())
            tied = {t: s for t, s in terminals.items() if abs(s - top_score) <= 0.05}
            if len(tied) > 1:
                opts = [{"value": _label(t), "confidence": float(s)} for t, s in sorted(tied.items(), key=lambda kv: -kv[1])]
                return {
                    "type": "ClarificationRequest",
                    "answer": {
                        "reason": "ambiguous_relation_value",
                        "question": f"Multiple values found for '{question}': {', '.join(o['value'] for o in opts)}. Which did you mean?",
                        "options": opts,
                    },
                    "trace": trace,
                    "latencies_ms": latencies,
                }

        best_t, best_s = max(terminals.items(), key=lambda kv: kv[1])
        best_chain = chains_dict[chain_idx_by_terminal[best_t]]["path"] if best_t in chain_idx_by_terminal else []
        return {
            "type": "Answer",
            "answer": {"value": _label(best_t), "confidence": float(best_s), "chain": best_chain},
            "trace": trace,
            "latencies_ms": latencies,
        }

    # ── raw HRR probe ─────────────────────────────────────────────────────

    def probe(self, payload: dict) -> dict:
        subject_eid = str(payload.get("subject_eid") or "").strip()
        relation = str(payload.get("relation") or "").strip()
        if not (subject_eid and relation):
            raise ValueError("subject_eid and relation are required")
        threshold = float(payload.get("threshold") or self.settings["probe_threshold"])

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        results = self.store.set_valued_probe(
            EntityId(subject_eid), relation, threshold=threshold
        )
        # Check whether fact_index was hit
        sk = subject_eid
        exact = self.store.fact_index.get((sk, relation), [])

        return {
            "subject_eid": subject_eid,
            "subject_label": _label(subject_eid),
            "relation": relation,
            "threshold": threshold,
            "used_exact_index": bool(exact),
            "results": [
                {
                    "eid": ok,
                    "label": _label(ok),
                    "score": float(s),
                    "hit_type": "direct" if abs(s - 1.0) < 1e-6 else "algebraic",
                }
                for ok, s in results
            ],
            "n_results": len(results),
        }

    # ── text / URL ingest ─────────────────────────────────────────────────

    @property
    def _extractor(self):
        """Configured fact extractor.

        Selection via NEXUS20_EXTRACTOR (default 'slm' = local Ollama qwen36).
        Set NEXUS20_EXTRACTOR=gemini to use the legacy Gemini path (requires
        GOOGLE_API_KEY).
        """
        if not hasattr(self, "_extractor_instance"):
            from nexus20.extraction_slm import make_extractor
            self._extractor_instance = make_extractor()
        return self._extractor_instance

    def _triples_to_facts_preview(self, triples: list) -> list[dict]:
        """Convert ExtractedTriples to JSON-serialisable dicts for preview."""
        from nexus20.extraction import is_likely_literal
        out = []
        for t in triples:
            # Resolve subject
            s_cands = self.table.resolve(t.subject)
            s_eid = s_cands[0][0].eid if (s_cands and s_cands[0][1] >= 0.9) else None
            s_label = self.table.label(s_cands[0][0]) if s_eid else t.subject
            # Resolve object
            obj_is_literal = is_likely_literal(t.object)
            if obj_is_literal:
                o_eid = None
                o_label = t.object
            else:
                o_cands = self.table.resolve(t.object)
                o_eid = o_cands[0][0].eid if (o_cands and o_cands[0][1] >= 0.9) else None
                o_label = self.table.label(o_cands[0][0]) if o_eid else t.object
            out.append({
                "subject": t.subject,
                "subject_eid": s_eid,
                "subject_label": s_label,
                "relation": t.relation,
                "object": t.object,
                "object_eid": o_eid,
                "object_label": o_label,
                "object_is_literal": obj_is_literal,
                "confidence": t.confidence,
                "source": t.source,
                "domain": t.domain,
            })
        return out

    def _commit_triples(self, triples: list) -> dict:
        """Register entities and facts from ExtractedTriples. Returns stats.

        With W5/W6 enabled (NEXUS20_TEMPORAL=1), each commit also writes an
        Event to the EventLog and runs the ConflictPolicy. Rejected /
        superseded facts are excluded from the HRR store rebuild.
        """
        from nexus20.extraction import is_likely_literal

        def _resolve_or_create(name: str) -> "EntityId":
            candidates = self.table.resolve(name)
            if candidates and candidates[0][1] >= 0.9:
                return candidates[0][0]
            return self.table.add(name)

        # W5/W6 hooks (lazy)
        use_temporal = __import__("os").environ.get("NEXUS20_TEMPORAL", "0") == "1"
        event_log = None
        policy = None
        rejected = 0
        superseded = 0
        if use_temporal:
            event_log = self._get_event_log()
            from nexus20.conflict import ConflictPolicy
            policy = ConflictPolicy()

        new_facts = []
        new_entities: list[str] = []
        for t in triples:
            # Subject always becomes an entity
            s_before = len(self.table)
            subj_eid = _resolve_or_create(t.subject)
            if len(self.table) > s_before:
                new_entities.append(t.subject)

            # Object: literal or entity
            if is_likely_literal(t.object):
                obj: "Union[EntityId, str]" = t.object  # type: ignore[assignment]
                obj_type = None
            else:
                o_before = len(self.table)
                obj_eid = _resolve_or_create(t.object)
                obj = obj_eid
                if len(self.table) > o_before:
                    new_entities.append(t.object)
                try:
                    obj_type = self.table.type_of(obj_eid)
                except Exception:
                    obj_type = None

            from nexus20.hrr_store import Fact as HRRFact
            from nexus20.canonicalizer import canonicalize_relation
            canon_rel = canonicalize_relation(t.relation)
            fact = HRRFact(subject=subj_eid, relation=canon_rel, object=obj)
            self.schema.observe(self.table.type_of(subj_eid), canon_rel,
                                obj_type if not is_likely_literal(t.object) else None)

            if use_temporal and event_log is not None and policy is not None:
                from nexus20.events import FactSpec, Provenance
                from nexus20.conflict import apply_decision
                obj_str = obj.eid if hasattr(obj, "eid") else str(obj)
                obj_is_ent = hasattr(obj, "eid")
                spec = FactSpec(subject=subj_eid.eid, relation=canon_rel,
                                object=obj_str, object_is_entity=obj_is_ent)
                decision = policy.decide(new_fact=spec,
                                         new_confidence=float(t.confidence),
                                         event_log=event_log,
                                         schema=self.schema)
                prov = Provenance(source=str(t.source), extractor="slm",
                                  confidence=float(t.confidence))
                ev = apply_decision(decision, event_log=event_log,
                                    new_fact=spec, provenance=prov)
                if decision.action == "reject":
                    rejected += 1
                    continue
                if decision.action == "supersede":
                    superseded += 1
                    # remove the prior in-memory fact so the HRR rebuild
                    # reflects the new view (will be re-built below).
                    self.store.facts = [
                        f for f in self.store.facts
                        if not (
                            isinstance(f.subject, EntityId)
                            and f.subject.eid == subj_eid.eid
                            and f.relation == canon_rel
                        )
                    ]
                if decision.action == "merge":
                    continue
            new_facts.append(fact)

        if new_facts:
            self.store.build(list(self.store.facts) + new_facts)
            if self._pipeline and self._pipeline.router:
                self._pipeline.router.refresh()
                self._pipeline.parser.relations = list(self.store.relations)
            self._mark_dirty()

        return {
            "added_facts": len(new_facts),
            "added_entities": len(new_entities),
            "new_entity_labels": new_entities[:20],
            "n_entities": len(self.table),
            "n_facts": len(self.store.facts),
        }

    # ── evidence retrieval for chat-LLM composition ─────────────────────

    def _retrieve_evidence(self, question: str, *, episode=None,
                            top_k: int = 8, min_score: float = 0.3) -> list[dict]:
        """Return top-K facts ranked by sentence cosine, with overlap guard.

        Reuses the same RawSentenceIndex the pipeline uses for its
        sentence-cosine fallback. When the disambiguator is confident about
        a subject, the search is restricted to that subject's facts; when
        not, it goes global. Token-overlap heuristic from
        ``pipeline._sentence_fallback`` filters off-topic high-cosine hits.

        Args:
            question: the user's raw message.
            episode: optional EpisodeBuffer; recent focus EIDs are added
                as candidate subjects so anaphora-rich follow-ups don't
                lose context.
            top_k: max facts returned.
            min_score: cosine floor — below this, drop the hit.
        """
        import re as _re
        pipe = self.pipeline
        if pipe.raw_index is None or not self.store.facts:
            return []

        # Disambiguate the subject. Reuse the cached disambiguator.
        intent = pipe.parser.parse(question)
        disambig = pipe._get_disambig()
        d = disambig.resolve(intent.subject_phrase)
        cands = list(d.candidates) if d.candidates else []
        confident_eids = [eid.eid for eid, sc in cands if sc >= 0.8]

        # Add recent episode-focus EIDs as fallback candidates so questions
        # like "who created him?" can use Iron Man as context.
        if episode is not None and getattr(episode, "focus", None):
            for entry in list(episode.focus)[:3]:
                if entry.eid not in confident_eids:
                    confident_eids.append(entry.eid)

        # Try subject-restricted first when we have any candidates.
        hits = []
        if confident_eids:
            hits = pipe.raw_index.route_from_subjects(
                confident_eids, question, top_k=top_k, threshold=min_score,
            )
        if not hits:
            hits = pipe.raw_index.route(question, top_k=top_k,
                                          threshold=min_score)

        # Token-overlap guard — same heuristic as pipeline._sentence_fallback.
        q_tokens = {t for t in _re.findall(r"[a-z0-9]+", question.lower())
                    if len(t) >= 3}

        def _overlaps(text: str) -> bool:
            tokens = {t for t in _re.findall(r"[a-z0-9]+", text.lower())
                      if len(t) >= 3}
            return bool(q_tokens & tokens)

        out: list[dict] = []
        for hit in hits:
            f = hit.fact
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
            try:
                s_label = self.table.label(EntityId(sk))
            except Exception:
                s_label = sk
            try:
                o_label = self.table.label(EntityId(ok))
            except Exception:
                o_label = ok
            rel = f.relation.replace("_", " ")
            # Accept if subject or relation overlaps the question, OR the
            # subject is on the episode focus stack (anaphora).
            if confident_eids and sk in confident_eids:
                accept = True  # already chosen as relevant
            else:
                accept = _overlaps(s_label) or _overlaps(rel) or _overlaps(o_label)
            if not accept:
                continue
            out.append({
                "subject_eid": sk,
                "subject_label": s_label,
                "relation": f.relation,
                "object_eid": ok if isinstance(f.object, EntityId) else None,
                "object_label": o_label,
                "score": float(hit.score),
            })
            if len(out) >= top_k:
                break
        return out

    # ── chat (W2) ─────────────────────────────────────────────────────────

    def chat(self, payload: dict) -> dict:
        """Realtime chat: routes to ingest or query based on classified intent.

        Payload:
          message:    text from user
          session_id: optional conversation key (defaults to "default")
          mode:       "auto" | "ingest" | "ask" (default "auto")
        """
        msg = str(payload.get("message") or "").strip()
        if not msg:
            raise ValueError("message is required")
        session_id = str(payload.get("session_id") or "default")
        mode = str(payload.get("mode") or "auto").lower()

        if mode not in ("auto", "ingest", "ask"):
            raise ValueError(f"unknown mode: {mode}")

        if mode == "auto":
            mode = self._classify_intent(msg)

        episode = self._get_session(session_id)

        if mode == "ingest":
            # Run extractor → commit → ack
            from nexus20.extraction import is_likely_literal  # noqa: F401  (used by _commit_triples)
            try:
                triples = self._extractor.extract(msg, domain="chat", source=f"chat:{session_id}")
            except Exception as exc:
                raise ValueError(f"Extraction failed: {exc}") from exc
            stats = self._commit_triples(triples)
            stats["extracted"] = len(triples)
            stats["triples"] = self._triples_to_facts_preview(triples)
            stats["kind"] = "ingest"
            stats["reply"] = self._ack_ingest(stats)
            episode.commit_turn(msg, stats["reply"])
            return stats

        # ask
        result = self.query_with_trace({"question": msg})
        # propagate to episode buffer (re-derive resolved subject from trace)
        ans_kind = result.get("type", "Answer")
        ans_obj = result.get("answer", {}) or {}
        reply_text: str
        if ans_kind == "Answer":
            reply_text = str(ans_obj.get("value") or "(no answer)")
        elif ans_kind == "AnswerSet":
            answers = ans_obj.get("answers") or []
            reply_text = ", ".join(a["value"] for a in answers[:5]) or "(no answer)"
        elif ans_kind == "ClarificationRequest":
            reply_text = str(ans_obj.get("question") or "(clarification needed)")
        else:
            reply_text = str(ans_obj)

        # update episode focus from disambig trace
        trace = result.get("trace") or {}
        cands = (trace.get("disambiguation") or {}).get("candidates") or []
        if cands:
            top = cands[0]
            episode.push_subject(top["eid"], top["label"], top.get("type") or None)
        terminals = (trace.get("collapse") or {}).get("terminals") or []
        if terminals:
            top = terminals[0]
            try:
                tt = self.table.type_of(EntityId(top["eid"]))
            except Exception:
                tt = None
            episode.push_answer(top["eid"], top["value"], tt)
        episode.commit_turn(msg, reply_text)

        return {
            "kind": "ask",
            "reply": reply_text,
            **result,
        }

    @staticmethod
    def _ack_ingest(stats: dict) -> str:
        n = stats.get("added_facts", 0)
        e = stats.get("added_entities", 0)
        if n == 0:
            return "I didn't find anything to remember in that."
        if e:
            return f"Got it — remembered {n} fact{'s' if n != 1 else ''} (added {e} new entit{'ies' if e != 1 else 'y'})."
        return f"Got it — remembered {n} fact{'s' if n != 1 else ''}."

    _RULE_QUESTION = __import__("re").compile(
        r"^\s*(who|what|when|where|why|how|which|whose|whom|"
        r"is|are|was|were|do|does|did|can|could|will|would|should|"
        r"has|have|had)\b",
        __import__("re").IGNORECASE,
    )

    def _classify_intent(self, msg: str) -> str:
        """Rule-first hybrid (B3): regex + question-mark, SLM tiebreak when ambiguous."""
        s = msg.strip()
        # Rule layer
        if s.endswith("?"):
            return "ask"
        if self._RULE_QUESTION.match(s):
            return "ask"
        # If it's clearly declarative (ends in ., contains a verb-y word), ingest.
        # Otherwise SLM tiebreak. Cheap: 1 token via Ollama with format=json.
        try:
            from nexus20 import ollama_client
            if not ollama_client.is_reachable():
                return "ingest"
            prompt = (
                "Classify the user's message as exactly one of: ASK or INGEST.\n"
                "ASK = a question seeking information.\n"
                "INGEST = a statement of fact to remember.\n"
                f"Message: {s!r}\n"
                "Answer with one word: ASK or INGEST."
            )
            out = ollama_client.generate(prompt, max_new_tokens=4, temperature=0.0).upper()
            return "ask" if "ASK" in out else "ingest"
        except Exception:
            return "ingest"

    def ingest_text_preview(self, payload: dict) -> dict:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("text is required")
        domain = str(payload.get("domain") or "text")
        source = str(payload.get("source") or "manual")
        try:
            triples = self._extractor.extract(text, domain=domain, source=source)
        except Exception as exc:
            raise ValueError(f"Extraction failed: {exc}") from exc
        result = {
            "extracted": len(triples),
            "triples": self._triples_to_facts_preview(triples),
        }
        if len(triples) == 0:
            import logging as _logging
            _logging.getLogger("nexus20.web").warning(
                "ingest_text_preview: 0 triples extracted for %d-char text (domain=%s)",
                len(text), domain)
        return result

    def ingest_text(self, payload: dict) -> dict:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("text is required")
        domain = str(payload.get("domain") or "text")
        source = str(payload.get("source") or "manual")
        try:
            triples = self._extractor.extract(text, domain=domain, source=source)
        except Exception as exc:
            raise ValueError(f"Extraction failed: {exc}") from exc
        stats = self._commit_triples(triples)
        stats["extracted"] = len(triples)
        stats["triples"] = self._triples_to_facts_preview(triples)
        return stats

    def ingest_url_preview(self, payload: dict) -> dict:
        url = str(payload.get("url") or "").strip()
        if not url:
            raise ValueError("url is required")
        domain = str(payload.get("domain") or "web")
        text, source = self._fetch_content(url)
        try:
            triples = self._extractor.extract(text, domain=domain, source=source)
        except Exception as exc:
            raise ValueError(f"Extraction failed: {exc}") from exc
        return {
            "source": source,
            "text_chars": len(text),
            "extracted": len(triples),
            "triples": self._triples_to_facts_preview(triples),
        }

    def ingest_url(self, payload: dict) -> dict:
        url = str(payload.get("url") or "").strip()
        if not url:
            raise ValueError("url is required")
        domain = str(payload.get("domain") or "web")
        text, source = self._fetch_content(url)
        try:
            triples = self._extractor.extract(text, domain=domain, source=source)
        except Exception as exc:
            raise ValueError(f"Extraction failed: {exc}") from exc
        stats = self._commit_triples(triples)
        stats["source"] = source
        stats["text_chars"] = len(text)
        stats["extracted"] = len(triples)
        stats["triples"] = self._triples_to_facts_preview(triples)
        return stats

    def _fetch_content(self, url: str) -> tuple[str, str]:
        from nexus20.extraction import fetch_url, fetch_wikipedia
        parsed_host = url.split("/")[2] if url.startswith("http") else ""
        if "wikipedia.org" in parsed_host:
            text, title = fetch_wikipedia(url)
            return text, f"wikipedia:{title}"
        if not url.startswith("http"):
            # Treat as Wikipedia article title
            text, title = fetch_wikipedia(url)
            return text, f"wikipedia:{title}"
        text = fetch_url(url)
        return text, url

    # ── settings ─────────────────────────────────────────────────────────

    def update_settings(self, payload: dict) -> dict:
        rebuild = False
        if "beam" in payload:
            self.settings["beam"] = max(1, int(payload["beam"]))
            rebuild = True
        if "max_depth" in payload:
            self.settings["max_depth"] = max(1, int(payload["max_depth"]))
            rebuild = True
        if "probe_threshold" in payload:
            self.settings["probe_threshold"] = float(payload["probe_threshold"])
            rebuild = True
        if "abstain_threshold" in payload:
            self.settings["abstain_threshold"] = float(payload["abstain_threshold"])
        if rebuild:
            self._build_pipeline()
        return {"settings": dict(self.settings)}

    # ── helpers ───────────────────────────────────────────────────────────

    def _mark_dirty(self) -> None:
        self._last_updated = time.time()
        try:
            self.table.save(self.table_path)
        except Exception:
            pass
        try:
            _save_facts(self.store.facts, self.store_path)
        except Exception:
            pass

    # ── graph API ─────────────────────────────────────────────────────────

    def graph_index(self) -> dict:
        degree_map: dict[str, int] = {}
        for f in self.store.facts:
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
            degree_map[sk] = degree_map.get(sk, 0) + 1
            degree_map[ok] = degree_map.get(ok, 0) + 1

        entities = []
        for eid in self.table.all_eids():
            entities.append({
                "eid": eid.eid,
                "label": self.table.label(eid),
                "type": self.table.type_of(eid) or "",
                "degree": degree_map.get(eid.eid, 0),
            })

        rel_counts: dict[str, int] = {}
        for f in self.store.facts:
            rel_counts[f.relation] = rel_counts.get(f.relation, 0) + 1

        edges = []
        for (st, pred), obj_types in self.schema.edges.items():
            edges.append({
                "subject_type": st,
                "predicate": pred,
                "object_types": sorted(obj_types),
            })

        return {
            "entities": entities,
            "relations": [{"name": r, "count": c} for r, c in sorted(rel_counts.items())],
            "schema": {
                "types": sorted(set(e["type"] for e in entities if e["type"])),
                "edges": edges,
                "predicates_by_type": {k: sorted(v) for k, v in self.schema.predicates_by_type.items()},
            },
        }

    def graph_neighborhood(self, eid_str: str) -> dict:
        eid = EntityId(eid_str)
        if eid not in self.table:
            raise ValueError(f"unknown entity: {eid_str}")

        entity = {
            "eid": eid.eid,
            "label": self.table.label(eid),
            "type": self.table.type_of(eid) or "",
            "aliases": sorted(self.table.aliases_of(eid)),
            "context": self.table.context_of(eid),
        }

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        outgoing: list[dict] = []
        incoming: list[dict] = []
        neighbor_eids: set[str] = set()

        for f in self.store.facts:
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)

            if sk == eid_str:
                outgoing.append({
                    "subject_eid": sk,
                    "subject_label": _label(sk),
                    "relation": f.relation,
                    "object_eid": ok,
                    "object_label": _label(ok),
                    "object_is_entity": isinstance(f.object, EntityId),
                })
                neighbor_eids.add(ok)

            if ok == eid_str:
                incoming.append({
                    "subject_eid": sk,
                    "subject_label": _label(sk),
                    "relation": f.relation,
                    "object_eid": ok,
                    "object_label": _label(ok),
                    "object_is_entity": isinstance(f.object, EntityId),
                })
                neighbor_eids.add(sk)

        neighbors = []
        for neid in sorted(neighbor_eids):
            try:
                nid = EntityId(neid)
                neighbors.append({
                    "eid": nid.eid,
                    "label": self.table.label(nid),
                    "type": self.table.type_of(nid) or "",
                })
            except KeyError:
                neighbors.append({"eid": neid, "label": neid, "type": ""})

        return {
            "entity": entity,
            "outgoing_facts": outgoing,
            "incoming_facts": incoming,
            "neighbors": neighbors,
        }

    def graph_schema(self) -> dict:
        types = set()
        for eid in self.table.all_eids():
            t = self.table.type_of(eid)
            if t:
                types.add(t)

        edges = []
        for (st, pred), obj_types in self.schema.edges.items():
            edges.append({
                "subject_type": st,
                "predicate": pred,
                "object_types": sorted(obj_types),
            })

        return {
            "types": sorted(types),
            "edges": edges,
            "predicates_by_type": {k: sorted(v) for k, v in self.schema.predicates_by_type.items()},
        }

    def graph_search(self, query: str, limit: int = 50) -> dict:
        q = query.lower().strip()
        if not q:
            return {"entities": [], "facts": []}

        entity_results = []
        for eid in self.table.all_eids():
            label = self.table.label(eid)
            etype = self.table.type_of(eid) or ""
            aliases = self.table.aliases_of(eid)
            score = 0.0
            if label.lower() == q:
                score = 1.0
            elif label.lower().startswith(q):
                score = 0.85
            elif q in label.lower():
                score = 0.7
            elif any(q in a.lower() for a in aliases):
                score = 0.55
            elif eid.eid.lower() == q:
                score = 0.5
            if score > 0:
                degree = sum(
                    1 for f in self.store.facts
                    if (f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)) == eid.eid
                    or (f.object.eid if isinstance(f.object, EntityId) else str(f.object)) == eid.eid
                )
                entity_results.append({
                    "eid": eid.eid, "label": label,
                    "type": etype, "degree": degree, "score": score,
                })

        entity_results.sort(key=lambda x: -x["score"])
        entity_results = entity_results[:limit]

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        fact_results = []
        for f in self.store.facts:
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
            sl = _label(sk)
            ol = _label(ok)
            rel = f.relation
            score = 0.0
            text = f"{sl} {rel} {ol}".lower()
            if q in text:
                score = 0.6
            if q == rel.lower():
                score = max(score, 0.9)
            if q in sl.lower() or q in ol.lower():
                score = max(score, 0.75)
            if score > 0:
                fact_results.append({
                    "subject_eid": sk, "subject_label": sl,
                    "relation": rel,
                    "object_eid": ok, "object_label": ol,
                    "object_is_entity": isinstance(f.object, EntityId),
                    "score": score,
                })

        fact_results.sort(key=lambda x: -x["score"])
        fact_results = fact_results[:limit]

        return {"entities": entity_results, "facts": fact_results}

    # ── CRUD: entity delete + patch ───────────────────────────────────────

    def delete_entity(self, eid_str: str) -> dict:
        eid = EntityId(eid_str)
        if eid not in self.table:
            raise ValueError(f"unknown entity: {eid_str}")

        label = self.table.label(eid)
        n_facts_before = len(self.store.facts)
        surviving_facts = [
            f for f in self.store.facts
            if (f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)) != eid_str
            and (f.object.eid if isinstance(f.object, EntityId) else str(f.object)) != eid_str
        ]
        n_deleted = n_facts_before - len(surviving_facts)

        del self.table._records[eid.eid]
        surfaces_to_remove = [
            s for s, eids in self.table._surface_index.items()
            if eid in eids
        ]
        for s in surfaces_to_remove:
            self.table._surface_index[s] = [e for e in self.table._surface_index[s] if e != eid]
            if not self.table._surface_index[s]:
                del self.table._surface_index[s]

        self.store.build(surviving_facts)
        if self._pipeline and self._pipeline.router:
            self._pipeline.router.refresh()
            self._pipeline.parser.relations = list(self.store.relations)
        self._mark_dirty()

        return {
            "deleted_entity": {"eid": eid_str, "label": label},
            "deleted_facts": n_deleted,
            "n_entities": len(self.table),
            "n_facts": len(self.store.facts),
        }

    def patch_entity(self, eid_str: str, payload: dict) -> dict:
        eid = EntityId(eid_str)
        if eid not in self.table:
            raise ValueError(f"unknown entity: {eid_str}")

        record = self.table._records[eid.eid]
        if "canonical" in payload and payload["canonical"]:
            old_canonical = record.canonical
            record.canonical = str(payload["canonical"]).strip()
            old_norm = _norm(old_canonical)
            record.aliases.discard(old_norm)
            new_norm = _norm(record.canonical)
            record.aliases.add(new_norm)
            self.table._surface_index.setdefault(new_norm, []).append(eid)

        if "type" in payload:
            record.type = str(payload["type"]).strip() or None

        if "aliases" in payload:
            for s in list(record.aliases):
                if s in self.table._surface_index:
                    self.table._surface_index[s] = [
                        e for e in self.table._surface_index[s] if e != eid
                    ]
                    if not self.table._surface_index[s]:
                        del self.table._surface_index[s]
            record.aliases.clear()
            record.aliases.add(_norm(record.canonical))
            for a in payload["aliases"]:
                n = _norm(str(a).strip())
                if n:
                    record.aliases.add(n)
            for s in record.aliases:
                self.table._surface_index.setdefault(s, []).append(eid)

        self._mark_dirty()
        return {
            "eid": eid.eid,
            "label": self.table.label(eid),
            "type": self.table.type_of(eid) or "",
            "aliases": sorted(self.table.aliases_of(eid)),
        }

    # ── CRUD: fact delete + patch ──────────────────────────────────────────

    def delete_fact(self, payload: dict) -> dict:
        subject_eid = str(payload.get("subject_eid") or "").strip()
        relation = str(payload.get("relation") or "").strip()
        object_eid = str(payload.get("object_eid") or "").strip()
        if not (subject_eid and relation and object_eid):
            raise ValueError("subject_eid, relation, and object_eid are required")

        n_before = len(self.store.facts)
        surviving = [
            f for f in self.store.facts
            if not (
                (f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)) == subject_eid
                and f.relation == relation
                and (f.object.eid if isinstance(f.object, EntityId) else str(f.object)) == object_eid
            )
        ]
        if len(surviving) == n_before:
            raise ValueError("fact not found")

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        self.store.build(surviving)
        if self._pipeline and self._pipeline.router:
            self._pipeline.router.refresh()
            self._pipeline.parser.relations = list(self.store.relations)
        self._mark_dirty()

        return {
            "deleted_fact": {
                "subject_eid": subject_eid,
                "subject_label": _label(subject_eid),
                "relation": relation,
                "object_eid": object_eid,
                "object_label": _label(object_eid),
            },
            "n_facts": len(self.store.facts),
        }

    def patch_fact(self, payload: dict) -> dict:
        subject_eid = str(payload.get("subject_eid") or "").strip()
        relation = str(payload.get("relation") or "").strip()
        object_eid = str(payload.get("object_eid") or "").strip()
        new_relation = payload.get("new_relation")
        new_object = payload.get("new_object")
        new_object_is_entity = payload.get("new_object_is_entity")

        if not (subject_eid and relation and object_eid):
            raise ValueError("subject_eid, relation, and object_eid are required to identify the fact")

        surviving = []
        target = None
        for f in self.store.facts:
            sk = f.subject.eid if isinstance(f.subject, EntityId) else str(f.subject)
            ok = f.object.eid if isinstance(f.object, EntityId) else str(f.object)
            if sk == subject_eid and f.relation == relation and ok == object_eid:
                target = f
                continue
            surviving.append(f)

        if target is None:
            raise ValueError("fact not found")

        final_relation = str(new_relation).strip() if new_relation is not None else relation
        final_object: Union[EntityId, str]
        if new_object is not None:
            if new_object_is_entity:
                final_object = EntityId(str(new_object).strip())
                if final_object not in self.table:
                    raise ValueError(f"unknown entity: {new_object}")
            else:
                final_object = str(new_object).strip()
        else:
            final_object = target.object

        new_fact = Fact(subject=target.subject, relation=final_relation, object=final_object)
        subj_type = self.table.type_of(target.subject)
        obj_type = None
        if isinstance(final_object, EntityId):
            try:
                obj_type = self.table.type_of(final_object)
            except KeyError:
                pass
        self.schema.observe(subj_type, final_relation, obj_type)

        surviving.append(new_fact)
        self.store.build(surviving)
        if self._pipeline and self._pipeline.router:
            self._pipeline.router.refresh()
            self._pipeline.parser.relations = list(self.store.relations)
        self._mark_dirty()

        def _label(s: str) -> str:
            try:
                return self.table.label(EntityId(s))
            except KeyError:
                return s

        return {
            "fact": {
                "subject_eid": subject_eid,
                "subject_label": _label(subject_eid),
                "relation": final_relation,
                "object_eid": final_object.eid if isinstance(final_object, EntityId) else str(final_object),
                "object_label": _label(
                    final_object.eid if isinstance(final_object, EntityId) else str(final_object)
                ),
                "object_is_entity": isinstance(final_object, EntityId),
            },
            "n_facts": len(self.store.facts),
        }


# ── HTTP handler ──────────────────────────────────────────────────────────────

class NexusWebHandler(BaseHTTPRequestHandler):
    state: WebState

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self._send_file(STATIC_DIR / "index.html")
            elif path == "/neural":
                self._send_file(NEURAL_DIR / "navigator.html")
            elif path.startswith("/neural/static/"):
                self._send_file(NEURAL_DIR / path.removeprefix("/neural/static/"))
            elif path.startswith("/static/"):
                self._send_file(STATIC_DIR / path.removeprefix("/static/"))
            elif path == "/api/status":
                self._send_json(self.state.status())
            elif path == "/api/entities":
                self._send_json(self.state.entities())
            elif path == "/api/facts":
                self._send_json(self.state.facts())
            elif path == "/api/graph/index":
                self._send_json(self.state.graph_index())
            elif path == "/api/graph/schema":
                self._send_json(self.state.graph_schema())
            elif path == "/api/graph/neighborhood":
                qs = parse_qs(urlparse(self.path).query)
                eid = qs.get("eid", [""])[0]
                if not eid:
                    self._send_error(HTTPStatus.BAD_REQUEST, "eid parameter required")
                    return
                self._send_json(self.state.graph_neighborhood(eid))
            elif path == "/api/graph/search":
                qs = parse_qs(urlparse(self.path).query)
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["50"])[0])
                self._send_json(self.state.graph_search(q, limit))
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path == "/api/ingest/text/preview/stream":
            self._handle_ingest_stream()
            return
        if path == "/api/ingest/url/preview/stream":
            self._handle_ingest_url_stream(commit=False)
            return
        if path == "/api/ingest/url/stream":
            self._handle_ingest_url_stream(commit=True)
            return
        if path == "/api/chat/llm/stream":
            self._handle_chat_llm_stream()
            return
        routes = {
            "/api/entities":             self.state.add_entity,
            "/api/facts":                self.state.add_fact,
            "/api/query":                self.state.query_with_trace,
            "/api/probe":                self.state.probe,
            "/api/settings":             self.state.update_settings,
            "/api/ingest/text":          self.state.ingest_text,
            "/api/ingest/text/preview":  self.state.ingest_text_preview,
            "/api/ingest/url":           self.state.ingest_url,
            "/api/ingest/url/preview":   self.state.ingest_url_preview,
            "/api/facts/delete":         self.state.delete_fact,
            "/api/facts/patch":         self.state.patch_fact,
            "/api/chat":                 self.state.chat,
        }
        try:
            payload = self._read_json()
            handler = routes.get(path)
            if handler is None:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            self._send_json(handler(payload))
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_DELETE(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path.startswith("/api/entities/"):
                eid = path.removeprefix("/api/entities/")
                payload = self._read_json()
                self._send_json(self.state.delete_entity(eid))
            elif path == "/api/facts":
                payload = self._read_json()
                self._send_json(self.state.delete_fact(payload))
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_PATCH(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path.startswith("/api/entities/"):
                eid = path.removeprefix("/api/entities/")
                payload = self._read_json()
                self._send_json(self.state.patch_entity(eid, payload))
            elif path == "/api/facts":
                payload = self._read_json()
                self._send_json(self.state.patch_fact(payload))
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _handle_ingest_url_stream(self, *, commit: bool = False) -> None:
        """Stream extraction over a fetched URL.

        Avoids the browser's ~30s fetch timeout by emitting SSE events as
        the extractor streams chunks. Caller should treat each ``data:``
        line as a JSON event matching the same schema as
        ``/api/ingest/text/preview/stream``.
        """
        try:
            payload = self._read_json()
            url = str(payload.get("url") or "").strip()
            if not url:
                self._send_error(HTTPStatus.BAD_REQUEST, "url is required")
                return
            domain = str(payload.get("domain") or "web")
            commit = bool(payload.get("commit", commit))

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def _emit(evt: dict) -> None:
                data = json.dumps(_to_jsonable(evt), ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            _emit({"type": "fetching", "url": url})
            try:
                text, source = self.state._fetch_content(url)
            except Exception as exc:
                _emit({"type": "error", "message": f"fetch failed: {exc}"})
                return
            _emit({"type": "fetched", "source": source, "text_chars": len(text)})

            extractor = self.state._extractor
            triples_accum: list = []
            for event in extractor.extract_stream(text, domain=domain, source=source):
                evt_data = dict(event)
                if event["type"] == "result":
                    triples_accum = event["triples"]
                    evt_data["triples"] = self.state._triples_to_facts_preview(triples_accum)
                _emit(evt_data)

            if commit and triples_accum:
                stats = self.state._commit_triples(triples_accum)
                _emit({"type": "committed", **stats})
        except Exception as exc:
            try:
                err = json.dumps({"type": "error", "message": str(exc)},
                                 ensure_ascii=False)
                self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

    def _handle_chat_llm_stream(self) -> None:
        """Memory-augmented chat: retrieve evidence → stream LLM tokens.

        SSE event types emitted:
          {type: "classify", mode: "ask" | "ingest"}
          {type: "evidence", facts: [...]}            (only on ask)
          {type: "ingest_progress", ...}              (chunks during ingest)
          {type: "ingest_result", added_facts, added_entities, triples}
          {type: "token", text}                       (one per LLM chunk)
          {type: "done", backend, evidence_count}
          {type: "error", message}
        """
        try:
            payload = self._read_json()
            message = str(payload.get("message") or "").strip()
            if not message:
                self._send_error(HTTPStatus.BAD_REQUEST, "message is required")
                return
            session_id = str(payload.get("session_id") or "default")
            mode = str(payload.get("mode") or "auto").lower()
            if mode not in ("auto", "ingest", "ask"):
                self._send_error(HTTPStatus.BAD_REQUEST, f"unknown mode: {mode}")
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def _emit(evt: dict) -> None:
                data = json.dumps(_to_jsonable(evt), ensure_ascii=False)
                try:
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass

            episode = self.state._get_session(session_id)

            if mode == "auto":
                mode = self.state._classify_intent(message)
            _emit({"type": "classify", "mode": mode})

            if mode == "ingest":
                # Mirror the existing streaming ingest, but live-route through
                # the chat session: extract → commit → ack. We skip running
                # the LLM for ingest acknowledgements (the ack is templated).
                try:
                    triples = self.state._extractor.extract(
                        message, domain="chat", source=f"chat:{session_id}",
                    )
                except Exception as exc:
                    _emit({"type": "error", "message": f"extract failed: {exc}"})
                    return
                stats = self.state._commit_triples(triples)
                ack = self.state._ack_ingest({**stats, "added_facts": stats.get("added_facts", 0)})
                _emit({
                    "type": "ingest_result",
                    "added_facts": stats.get("added_facts", 0),
                    "added_entities": stats.get("added_entities", 0),
                    "triples": self.state._triples_to_facts_preview(triples),
                })
                episode.append_message("user", message)
                episode.append_message("assistant", ack)
                episode.commit_turn(message, ack)
                _emit({"type": "token", "text": ack})
                _emit({"type": "done", "backend": None, "evidence_count": 0})
                return

            # ── ask path ────────────────────────────────────────────────
            evidence = self.state._retrieve_evidence(
                message, episode=episode, top_k=8,
            )
            _emit({"type": "evidence", "facts": evidence})

            from nexus20 import chat_composer
            if not chat_composer.is_any_available():
                msg = ("No LLM backend reachable. Set GOOGLE_API_KEY for Gemini "
                       "or run Ollama with a chat-capable model.")
                _emit({"type": "error", "message": msg})
                return

            history = episode.history_pairs(pairs=chat_composer.MAX_HISTORY_PAIRS)
            backend = chat_composer.selected_backend()
            collected: list[str] = []
            try:
                for chunk in chat_composer.compose_stream(
                    user_message=message,
                    evidence=evidence,
                    history=history,
                    backend=backend,
                ):
                    if not chunk:
                        continue
                    collected.append(chunk)
                    _emit({"type": "token", "text": chunk})
            except Exception as exc:
                _emit({"type": "error", "message": f"{backend} compose failed: {exc}"})
                return

            assistant_text = "".join(collected).strip()
            episode.append_message("user", message)
            episode.append_message("assistant", assistant_text)
            episode.commit_turn(message, assistant_text)
            _emit({
                "type": "done",
                "backend": backend,
                "evidence_count": len(evidence),
            })
        except Exception as exc:
            try:
                err = json.dumps({"type": "error", "message": str(exc)},
                                 ensure_ascii=False)
                self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

    def _handle_ingest_stream(self) -> None:
        try:
            payload = self._read_json()
            text = str(payload.get("text") or "").strip()
            if not text:
                self._send_error(HTTPStatus.BAD_REQUEST, "text is required")
                return
            domain = str(payload.get("domain") or "text")
            source = str(payload.get("source") or "manual")

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            from nexus20.extraction import ExtractedTriple, _deduplicate
            extractor = self.state._extractor
            triples_accum = []
            for event in extractor.extract_stream(text, domain=domain, source=source):
                evt_data = dict(event)
                if event["type"] == "result":
                    triples_accum = event["triples"]
                    evt_data["triples"] = self.state._triples_to_facts_preview(triples_accum)
                data = json.dumps(_to_jsonable(evt_data), ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            if not triples_accum:
                done_data = json.dumps(_to_jsonable({"type": "done", "elapsed_s": 0}),
                                       ensure_ascii=False)
                self.wfile.write(f"data: {done_data}\n\n".encode("utf-8"))
                self.wfile.flush()
        except Exception as exc:
            err = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            try:
                self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(self, payload: Any, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message, "status": status.value}, status=status)

    def _send_file(self, path: Path) -> None:
        resolved = path.resolve()
        static_root = STATIC_DIR.resolve()
        if static_root not in resolved.parents and resolved != static_root:
            self._send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not resolved.is_file():
            self._send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        body = resolved.read_bytes()
        content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# ── entrypoint ────────────────────────────────────────────────────────────────

def _load_state(
    store_path: Path,
    table_path: Path,
    *,
    beam: int,
    max_depth: int,
    probe_threshold: float,
    abstain_threshold: float,
) -> WebState:
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    table = EntityTable.load(table_path) if table_path.exists() else EntityTable()
    facts = _load_facts(store_path)
    schema = _infer_schema(table, facts)
    from nexus20.encoder import TextEncoder
    store = HRRStore(probe_threshold=probe_threshold)
    if facts:
        store.build(facts)
    return WebState(
        store, table, schema, store_path, table_path,
        beam=beam,
        max_depth=max_depth,
        probe_threshold=probe_threshold,
        abstain_threshold=abstain_threshold,
    )


def run_web_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8768,
    store_path: Optional[Path] = None,
    table_path: Optional[Path] = None,
    beam: int = 4,
    max_depth: int = 4,
    probe_threshold: float = 0.15,
    abstain_threshold: float = 0.0,
) -> None:
    store_path = Path(store_path) if store_path else DEFAULT_STORE_PATH
    table_path = Path(table_path) if table_path else DEFAULT_TABLE_PATH

    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    print("Initialising NEXUS-20...", flush=True)
    NexusWebHandler.state = _load_state(
        store_path, table_path,
        beam=beam, max_depth=max_depth,
        probe_threshold=probe_threshold, abstain_threshold=abstain_threshold,
    )
    s = NexusWebHandler.state.status()
    print(f"EntityTable: {s['n_entities']} entities  HRRStore: {s['n_facts']} facts  "
          f"Relations: {s['n_relations']}", flush=True)
    server = ThreadingHTTPServer((host, port), NexusWebHandler)
    print(f"NEXUS-20 web UI running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus20-web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    parser.add_argument("--table", default=str(DEFAULT_TABLE_PATH))
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--probe-threshold", type=float, default=0.15)
    parser.add_argument("--abstain-threshold", type=float, default=0.0)
    args = parser.parse_args(argv)
    run_web_server(
        host=args.host, port=args.port,
        store_path=Path(args.store), table_path=Path(args.table),
        beam=args.beam, max_depth=args.max_depth,
        probe_threshold=args.probe_threshold, abstain_threshold=args.abstain_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

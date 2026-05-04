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
  POST /api/ingest/text/preview   — 2-pass Gemini extract preview (no write)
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

import numpy as np

from nexus20.disambiguator import Disambiguator
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.pipeline import Nexus20Pipeline
from nexus20.schema import RelationSchema


STATIC_DIR = Path(__file__).with_name("web_static")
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
        self._build_pipeline()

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
    def _extractor(self) -> "GeminiExtractor":  # type: ignore[name-defined]
        if not hasattr(self, "_extractor_instance"):
            from nexus20.extraction import GeminiExtractor
            self._extractor_instance = GeminiExtractor()
        return self._extractor_instance  # type: ignore[return-value]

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
        """Register entities and facts from ExtractedTriples. Returns stats."""
        from nexus20.extraction import is_likely_literal

        def _resolve_or_create(name: str) -> "EntityId":
            candidates = self.table.resolve(name)
            if candidates and candidates[0][1] >= 0.9:
                return candidates[0][0]
            return self.table.add(name)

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
            fact = HRRFact(subject=subj_eid, relation=t.relation, object=obj)
            self.schema.observe(self.table.type_of(subj_eid), t.relation,
                                obj_type if not is_likely_literal(t.object) else None)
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
        return {
            "extracted": len(triples),
            "triples": self._triples_to_facts_preview(triples),
        }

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


# ── HTTP handler ──────────────────────────────────────────────────────────────

class NexusWebHandler(BaseHTTPRequestHandler):
    state: WebState

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # suppress request logging

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self._send_file(STATIC_DIR / "index.html")
            elif path.startswith("/static/"):
                self._send_file(STATIC_DIR / path.removeprefix("/static/"))
            elif path == "/api/status":
                self._send_json(self.state.status())
            elif path == "/api/entities":
                self._send_json(self.state.entities())
            elif path == "/api/facts":
                self._send_json(self.state.facts())
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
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

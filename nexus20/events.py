"""Append-only event log + temporal current-view (W5 Phase B).

Option E2 from PLAN_PHASE_B_C.md: valid-time only (assert / supersede /
retract). Bi-temporal (E1) is a future migration; the on-disk schema below
already includes a ``ts`` field so the migration is additive — fields that
E1 needs but E2 doesn't simply default to safe values.

On-disk format: ``events.jsonl`` — one event per line. Reading the whole
file builds the current view (and is plenty fast for the bench's
N≤10000 corpus). Larger workloads can add a snapshot/delta scheme (E3)
without changing the public API.

Event schema:
{
    "event_id":   "ev_000123",
    "ts":         "2026-05-06T14:22:01.123Z",      # transaction time
    "valid_from": "2024-01-15"  | null,             # valid-time start (ISO)
    "valid_to":   "2025-03-01"  | null,             # valid-time end   (ISO)
    "op":         "assert" | "supersede" | "retract",
    "fact":       {"subject": "ent_X", "relation": "rel", "object": "ent_Y" | "literal",
                   "object_is_entity": true/false},
    "supersedes": "ev_000099" | null,
    "provenance": {"source": "...", "extractor": "...", "confidence": 0.91}
}
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger("nexus20.events")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_ts(value: Optional[str]) -> Optional[_dt.datetime]:
    if not value:
        return None
    # Accept date-only (YYYY-MM-DD) or full ISO
    try:
        if len(value) == 10:
            return _dt.datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=_dt.timezone.utc)
        # tolerate trailing Z
        v = value.replace("Z", "+00:00")
        return _dt.datetime.fromisoformat(v)
    except Exception:
        logger.warning("could not parse ts %r — treating as None", value)
        return None


@dataclass
class Provenance:
    source: str = ""
    extractor: str = ""
    confidence: float = 1.0
    extra: dict = field(default_factory=dict)


@dataclass
class FactSpec:
    subject: str
    relation: str
    object: str
    object_is_entity: bool = False


@dataclass
class Event:
    event_id: str
    ts: str
    valid_from: Optional[str]
    valid_to: Optional[str]
    op: str
    fact: FactSpec
    supersedes: Optional[str] = None
    provenance: Provenance = field(default_factory=Provenance)

    def to_json(self) -> dict:
        return {
            "event_id": self.event_id,
            "ts": self.ts,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "op": self.op,
            "fact": asdict(self.fact),
            "supersedes": self.supersedes,
            "provenance": asdict(self.provenance),
        }

    @classmethod
    def from_json(cls, row: dict) -> "Event":
        prov = row.get("provenance") or {}
        return cls(
            event_id=row["event_id"],
            ts=row["ts"],
            valid_from=row.get("valid_from"),
            valid_to=row.get("valid_to"),
            op=row["op"],
            fact=FactSpec(**row["fact"]),
            supersedes=row.get("supersedes"),
            provenance=Provenance(
                source=prov.get("source", ""),
                extractor=prov.get("extractor", ""),
                confidence=float(prov.get("confidence", 1.0)),
                extra={k: v for k, v in prov.items()
                       if k not in ("source", "extractor", "confidence")},
            ),
        )


class EventLog:
    """Append-only persistent log."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._events: list[Event] = []
        self._lock = threading.Lock()
        self._counter = 0
        if self.path and self.path.exists():
            self._load()

    # ── persistence ───────────────────────────────────────────────────────

    def _load(self) -> None:
        assert self.path is not None
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._events.append(Event.from_json(json.loads(line)))
                except Exception as exc:
                    logger.warning("skipping malformed event line: %s", exc)
        # set counter to max id seen
        for ev in self._events:
            try:
                n = int(ev.event_id.split("_")[-1])
                self._counter = max(self._counter, n)
            except Exception:
                pass

    def _next_id(self) -> str:
        self._counter += 1
        return f"ev_{self._counter:06d}"

    def _persist(self, ev: Event) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev.to_json(), ensure_ascii=False) + "\n")

    # ── append ────────────────────────────────────────────────────────────

    def assert_fact(self, fact: FactSpec, *,
                    valid_from: Optional[str] = None,
                    valid_to: Optional[str] = None,
                    provenance: Optional[Provenance] = None) -> Event:
        with self._lock:
            ev = Event(
                event_id=self._next_id(),
                ts=_now_iso(),
                valid_from=valid_from,
                valid_to=valid_to,
                op="assert",
                fact=fact,
                provenance=provenance or Provenance(),
            )
            self._events.append(ev)
            self._persist(ev)
            return ev

    def supersede(self, fact: FactSpec, *,
                  supersedes_event_id: str,
                  valid_from: Optional[str] = None,
                  provenance: Optional[Provenance] = None) -> Event:
        """Record a supersede. Caller is expected to also close out the
        previous fact's valid_to (we do that automatically here)."""
        with self._lock:
            close_ts = valid_from or _now_iso()[:10]
            # find the prior event and close its window in our in-memory copy
            for ev in self._events:
                if ev.event_id == supersedes_event_id and ev.valid_to is None:
                    ev.valid_to = close_ts
                    # We do NOT rewrite the file — instead we append a
                    # zero-cost retract pseudo-event so the log stays
                    # append-only.
                    closer = Event(
                        event_id=self._next_id(),
                        ts=_now_iso(),
                        valid_from=ev.valid_from,
                        valid_to=close_ts,
                        op="retract",
                        fact=ev.fact,
                        supersedes=ev.event_id,
                        provenance=provenance or Provenance(),
                    )
                    self._events.append(closer)
                    self._persist(closer)
                    break
            new_ev = Event(
                event_id=self._next_id(),
                ts=_now_iso(),
                valid_from=valid_from or close_ts,
                valid_to=None,
                op="supersede",
                fact=fact,
                supersedes=supersedes_event_id,
                provenance=provenance or Provenance(),
            )
            self._events.append(new_ev)
            self._persist(new_ev)
            return new_ev

    def retract(self, fact: FactSpec, *,
                event_id: str,
                valid_to: Optional[str] = None,
                provenance: Optional[Provenance] = None) -> Event:
        with self._lock:
            close_ts = valid_to or _now_iso()[:10]
            for ev in self._events:
                if ev.event_id == event_id:
                    ev.valid_to = close_ts
                    break
            r = Event(
                event_id=self._next_id(),
                ts=_now_iso(),
                valid_from=None,
                valid_to=close_ts,
                op="retract",
                fact=fact,
                supersedes=event_id,
                provenance=provenance or Provenance(),
            )
            self._events.append(r)
            self._persist(r)
            return r

    # ── read ──────────────────────────────────────────────────────────────

    def all_events(self) -> list[Event]:
        return list(self._events)

    def current_view(self, as_of: Optional[str] = None) -> list[FactSpec]:
        """Return the set of facts valid at ``as_of`` (or "now").

        A fact is "live" if:
          - its event is an assert or supersede (not retract)
          - valid_from <= as_of (or valid_from is None)
          - valid_to is None OR valid_to > as_of
        """
        target = _parse_ts(as_of) if as_of else _dt.datetime.now(_dt.timezone.utc)
        out: list[FactSpec] = []
        for ev in self._events:
            if ev.op == "retract":
                continue
            vf = _parse_ts(ev.valid_from)
            vt = _parse_ts(ev.valid_to)
            if vf is not None and vf > target:
                continue
            if vt is not None and vt <= target:
                continue
            out.append(ev.fact)
        # de-dup (subject, relation, object) — last-wins
        dedup: dict[tuple, FactSpec] = {}
        for f in out:
            dedup[(f.subject, f.relation, f.object, f.object_is_entity)] = f
        return list(dedup.values())

    def history(self, subject: str, relation: Optional[str] = None) -> list[Event]:
        return [
            ev for ev in self._events
            if ev.fact.subject == subject
            and (relation is None or ev.fact.relation == relation)
        ]

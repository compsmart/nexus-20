"""Stable opaque entity IDs + alias / type registry.

The HRR substrate binds over EntityIds (not surface strings), so two entities
that share a surface name (Alice Smith vs Alice Jones) are independent vectors.
The EntityTable is the only place that knows about surface forms.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence


_NORM_RE = re.compile(r"[^a-z0-9 ]+")


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", text.lower().replace("_", " ")).strip()


@dataclass(frozen=True)
class EntityId:
    eid: str

    def __str__(self) -> str:
        return self.eid


@dataclass
class _EntityRecord:
    eid: EntityId
    canonical: str
    type: str | None
    aliases: set[str] = field(default_factory=set)
    context: dict = field(default_factory=dict)


class EntityTable:
    """In-memory entity registry. JSON-serialisable via to_dict / from_dict."""

    def __init__(self) -> None:
        self._records: dict[str, _EntityRecord] = {}
        self._surface_index: dict[str, list[EntityId]] = {}
        self._counter = 0

    # ------------------------------------------------------------------
    def add(
        self,
        canonical: str,
        *,
        type: str | None = None,
        aliases: Sequence[str] = (),
        context: Mapping[str, object] | None = None,
        eid: str | None = None,
    ) -> EntityId:
        """Register an entity. Returns its EntityId."""
        if eid is None:
            self._counter += 1
            eid = f"ent_{self._counter:05d}"
        entity_id = EntityId(eid)
        record = _EntityRecord(
            eid=entity_id,
            canonical=canonical,
            type=type,
            aliases={_norm(canonical), *(_norm(a) for a in aliases)},
            context=dict(context or {}),
        )
        record.aliases.discard("")
        self._records[eid] = record
        for surface in record.aliases:
            self._surface_index.setdefault(surface, []).append(entity_id)
        return entity_id

    def add_alias(self, eid: EntityId, alias: str) -> None:
        record = self._records[eid.eid]
        n = _norm(alias)
        if not n or n in record.aliases:
            return
        record.aliases.add(n)
        self._surface_index.setdefault(n, []).append(eid)

    # ------------------------------------------------------------------
    def resolve(
        self,
        surface: str,
        *,
        context: Mapping[str, object] | None = None,
    ) -> list[tuple[EntityId, float]]:
        """Return ranked candidates for a surface form.

        Score is 1.0 for exact alias matches, lower for substring/prefix overlaps.
        Context (when provided) boosts records whose stored context overlaps.
        """
        n = _norm(surface)
        if not n:
            return []
        candidates: dict[EntityId, float] = {}

        for cand in self._surface_index.get(n, []):
            candidates[cand] = max(candidates.get(cand, 0.0), 1.0)

        if not candidates:
            for alias_surface, eids in self._surface_index.items():
                if alias_surface in n.split() or n in alias_surface.split():
                    for cand in eids:
                        candidates[cand] = max(candidates.get(cand, 0.0), 0.6)

        if context:
            for cand, score in list(candidates.items()):
                ctx = self._records[cand.eid].context
                overlap = sum(1 for k, v in context.items() if ctx.get(k) == v)
                if overlap:
                    candidates[cand] = min(1.0, score + 0.1 * overlap)

        return sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)

    # ------------------------------------------------------------------
    def label(self, eid: EntityId) -> str:
        return self._records[eid.eid].canonical

    def type_of(self, eid: EntityId) -> str | None:
        return self._records[eid.eid].type

    def aliases_of(self, eid: EntityId) -> set[str]:
        return set(self._records[eid.eid].aliases)

    def context_of(self, eid: EntityId) -> dict:
        return dict(self._records[eid.eid].context)

    def all_eids(self) -> list[EntityId]:
        return [r.eid for r in self._records.values()]

    def __contains__(self, eid: object) -> bool:
        if isinstance(eid, EntityId):
            return eid.eid in self._records
        return False

    def __len__(self) -> int:
        return len(self._records)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "counter": self._counter,
            "records": [
                {
                    "eid": r.eid.eid,
                    "canonical": r.canonical,
                    "type": r.type,
                    "aliases": sorted(r.aliases),
                    "context": r.context,
                }
                for r in self._records.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EntityTable":
        table = cls()
        table._counter = int(data.get("counter", 0))
        for item in data.get("records", []):
            entity_id = EntityId(item["eid"])
            record = _EntityRecord(
                eid=entity_id,
                canonical=item["canonical"],
                type=item.get("type"),
                aliases=set(item.get("aliases") or []),
                context=dict(item.get("context") or {}),
            )
            table._records[entity_id.eid] = record
            for surface in record.aliases:
                table._surface_index.setdefault(surface, []).append(entity_id)
        return table

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EntityTable":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

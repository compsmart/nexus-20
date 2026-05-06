"""Conflict resolution policy (W6 Phase C).

Plan option F2: confidence-weighted supersede. When a new fact
``(subject, relation, *)`` arrives and the relation is *functional*
(cardinality=1 in RelationSchema usage so far), the new fact:

  - SUPERSEDES the existing one if new_confidence >= existing_confidence - margin
  - is REJECTED otherwise (existing wins)

For non-functional relations (e.g. ``has_object``, ``knows_about``), both
facts coexist — the system stays set-valued.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .events import Event, EventLog, FactSpec, Provenance
from .schema import RelationSchema

logger = logging.getLogger("nexus20.conflict")


# Relations that are typically single-valued. Pulled from the canonical
# vocabulary; can be overridden at runtime by passing functional_relations=
# to ConflictPolicy.
DEFAULT_FUNCTIONAL_RELATIONS = frozenset({
    "located_at",
    "is_a",
    "named",
    "came_from",
    "moved_to",
    "is_part_of",
    "occurred_at",
    "measured_as",
    # Common extracted relations that should also be functional:
    "ceo_of",
    "president_of",
    "founded_in",
    "born_in",
    "born_on",
    "died_on",
    "headquartered_in",
    "located_in_country",
    "located_in_state",
    "located_in_city",
})


@dataclass
class ConflictDecision:
    action: str          # "assert" | "supersede" | "reject" | "merge"
    reason: str          # human-readable rationale
    superseded_event_id: Optional[str] = None


class ConflictPolicy:
    """F2 confidence-weighted policy.

    ``margin``: a new fact must be at least (existing_confidence - margin)
    in confidence to win. Default 0.05 — slight tolerance.
    """

    def __init__(self, *,
                 margin: float = 0.05,
                 functional_relations: Optional[frozenset[str]] = None) -> None:
        self.margin = margin
        self.functional = functional_relations or DEFAULT_FUNCTIONAL_RELATIONS

    def is_functional(self, relation: str, schema: Optional[RelationSchema] = None) -> bool:
        if relation in self.functional:
            return True
        # Heuristic: predicates whose name starts with "is_" or contains
        # "_at"/"_in" tend to be functional. Conservative default off.
        return False

    def decide(self, *,
               new_fact: FactSpec,
               new_confidence: float,
               event_log: EventLog,
               schema: Optional[RelationSchema] = None) -> ConflictDecision:
        """Decide what to do with ``new_fact``.

        Looks up live events on the same (subject, relation) and applies
        the policy.
        """
        if not self.is_functional(new_fact.relation, schema):
            return ConflictDecision("assert", "non-functional relation; coexist")

        # Find live events for the same (subject, relation).
        live: list[Event] = []
        for ev in event_log.all_events():
            if ev.op == "retract":
                continue
            if ev.fact.subject != new_fact.subject:
                continue
            if ev.fact.relation != new_fact.relation:
                continue
            if ev.valid_to is not None:
                continue
            live.append(ev)

        if not live:
            return ConflictDecision("assert", "no prior fact")

        # Same value? It's a duplicate; keep as is.
        for ev in live:
            if ev.fact.object == new_fact.object \
               and ev.fact.object_is_entity == new_fact.object_is_entity:
                return ConflictDecision("merge", "duplicate of existing fact",
                                        superseded_event_id=ev.event_id)

        # Different value — pick by confidence.
        prev = max(live, key=lambda e: e.provenance.confidence)
        prev_conf = prev.provenance.confidence
        if new_confidence + self.margin >= prev_conf:
            return ConflictDecision(
                "supersede",
                f"new conf {new_confidence:.2f} ≥ prev {prev_conf:.2f} − {self.margin}",
                superseded_event_id=prev.event_id,
            )
        return ConflictDecision(
            "reject",
            f"new conf {new_confidence:.2f} < prev {prev_conf:.2f} − {self.margin}",
            superseded_event_id=prev.event_id,
        )


def apply_decision(decision: ConflictDecision, *,
                   event_log: EventLog,
                   new_fact: FactSpec,
                   provenance: Provenance,
                   valid_from: Optional[str] = None,
                   valid_to: Optional[str] = None) -> Optional[Event]:
    """Run the side-effect implied by ``decision``. Returns the new event
    (or None if rejected/merged-as-duplicate)."""
    if decision.action == "assert":
        return event_log.assert_fact(new_fact, valid_from=valid_from,
                                     valid_to=valid_to, provenance=provenance)
    if decision.action == "supersede" and decision.superseded_event_id:
        return event_log.supersede(new_fact,
                                   supersedes_event_id=decision.superseded_event_id,
                                   valid_from=valid_from, provenance=provenance)
    if decision.action == "reject":
        logger.info("conflict policy rejected fact: %s", decision.reason)
        return None
    if decision.action == "merge":
        return None
    return None

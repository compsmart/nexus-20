"""Relation canonicalizer: maps granular extracted relations to a fixed vocabulary.

This is the production module that gets integrated into the nexus-20 pipeline.

Strategy:
  1. Define a canonical vocabulary (~18 relations) with natural language descriptions
  2. At ingestion: constrain the extraction prompt to use canonical relations
  3. For already-ingested data: use a hybrid mapping approach that preserves
     FactRouter sentence-level context while collapsing the relation dimension

The key insight from experiments v1/v2 is that bare relation names are terrible
for embedding matching. The fix is NOT to map after extraction - it's to constrain
DURING extraction so that the LLM picks from a fixed vocabulary from the start.

For existing data, we provide a manual mapping curated from the 122 unique relations,
since automatic mapping (cosine-based) has near-zero confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence


# ── Canonical Vocabulary ────────────────────────────────────────────────────────

CANONICAL_RELATIONS = {
    "is_a": {
        "desc": "is a type, kind, or class of thing",
        "synonyms": ["is a", "is an", "type of", "kind of", "class of", "classified as", "categorized as", "role of", "job of", "occupation of", "profession of"],
    },
    "named": {
        "desc": "has a name, title, or identifier",
        "synonyms": ["named", "called", "known as", "identified as", "labeled", "titled", "is called", "is named"],
    },
    "located_at": {
        "desc": "is located, situated, or found at a place",
        "synonyms": ["located at", "situated in", "found at", "positioned at", "in", "at", "near", "across from", "next to", "behind", "by", "beside", "dining at", "at restaurant", "hovering near", "leaning against", "adjacent to"],
    },
    "has_attribute": {
        "desc": "has a property, feature, characteristic, marking, or decoration",
        "synonyms": ["has attribute", "with", "marked with", "engraved with", "decorated with", "inscribed with", "featuring", "bearing", "has", "characterized by", "colored", "colored as", "described as", "status", "pattern", "notches"],
    },
    "has_object": {
        "desc": "possesses, carries, holds, or has an object or item",
        "synonyms": ["has", "carries", "carried", "holds", "held", "holding", "gripping", "possesses", "wearing", "wore", "with", "has object", "has item", "was carrying", "was holding", "was wearing"],
    },
    "moved_to": {
        "desc": "moved, went, ran, stepped, or approached toward a place or person",
        "synonyms": ["moved to", "went to", "ran toward", "ran to", "approached", "stepped in", "stepped into", "ducked into", "vanished into", "headed to", "turned toward", "went inside", "entered"],
    },
    "came_from": {
        "desc": "came from, originated from, or left a place",
        "synonyms": ["came from", "from", "originated from", "left from", "stepped off", "arrived from", "departed from", "from location"],
    },
    "communicated": {
        "desc": "said, whispered, stated, replied, told, or expressed something",
        "synonyms": ["said", "whispered", "stated", "replied", "told", "chuckled", "addressed", "mentioned", "spoke", "expressed", "remarked", "commented"],
    },
    "asked_about": {
        "desc": "asked, inquired, or questioned about something",
        "synonyms": ["asked", "asked about", "inquired about", "questioned about", "wondered about", "asked regarding"],
    },
    "instructed_to": {
        "desc": "was instructed, told, directed, or supposed to do something",
        "synonyms": ["instructed to", "told to", "directed to", "ordered to", "supposed to", "meant to", "was to", "was supposed to", "assigned to", "had to", "mission to", "purpose to", "was there to", "contact for", "sent to"],
    },
    "knows_about": {
        "desc": "has knowledge, information, or awareness about something",
        "synonyms": ["knows about", "has information about", "aware of", "informed about", "knows", "has intelligence about", "learned of", "discovered", "realized"],
    },
    "measured_as": {
        "desc": "has a numerical value, measurement, cost, price, time, or formula",
        "synonyms": ["costs", "measures", "weighs", "cost", "price", "value", "time", "humidity", "formula", "temperature", "at time", "was time", "duration", "amount", "quantity"],
    },
    "gave_to": {
        "desc": "gave, handed, transferred, or delivered something to someone",
        "synonyms": ["gave", "handed", "transferred", "delivered", "passed", "showed", "tucked", "slipped", "fed", "fed with", "provided"],
    },
    "received_from": {
        "desc": "received, was given, or obtained something from someone",
        "synonyms": ["received from", "was given", "obtained from", "got from", "had receipt for", "left", "was left", "found", "was handed", "picked up"],
    },
    "is_part_of": {
        "desc": "is a component, part, member, or relative of something larger",
        "synonyms": ["part of", "belongs to", "member of", "component of", "of", "sister of", "brother of", "related to", "family of", "section of"],
    },
    "occurred_at": {
        "desc": "happened, occurred, or took place at a time or occasion",
        "synonyms": ["happened at", "occurred at", "took place at", "during", "happened on", "when", "on occasion", "upon", "at moment of", "at time of", "dropped when", "was in during"],
    },
    "saw": {
        "desc": "saw, noticed, observed, or looked at something",
        "synonyms": ["saw", "noticed", "observed", "looked at", "looked up at", "spotted", "witnessed", "perceived", "eyes darting to", "pointed to", "pointing to", "indicated"],
    },
    "related_to": {
        "desc": "has a miscellaneous relationship not fitting other categories",
        "synonyms": ["related to", "associated with", "connected to", "involved with", "concerning", "regarding", "about"],
    },
}


# ── Manual mapping for existing 122 relations ──────────────────────────────────
# Curated by hand since automatic mapping has near-zero confidence.
# This maps the 122 unique relations from the story KB to canonical forms.

MANUAL_MAPPING = {
    # Identity & classification
    "is_a": "is_a",
    "has_job": "is_a",
    "is_called": "named",
    "is_named": "named",
    "addressed_as": "named",
    "is_model": "has_attribute",
    "was_model": "has_attribute",
    "is_sister_of": "is_part_of",
    "description": "has_attribute",
    "status": "has_attribute",
    "was": "is_a",
    "is": "is_a",

    # Spatial & location
    "located_at": "located_at",
    "in": "located_at",
    "across_from": "located_at",
    "next_to": "located_at",
    "behind": "located_at",
    "at_diner": "located_at",
    "hovering_near": "located_at",
    "leaning_against": "located_at",
    "of_apothecary": "located_at",
    "was_in": "located_at",
    "was_room": "located_at",
    "was_in_sector_7_for": "located_at",

    # Movement
    "arrived_at": "moved_to",
    "approached": "moved_to",
    "approached_elias": "moved_to",
    "ran_toward": "moved_to",
    "stepped_in": "moved_to",
    "stepped_off": "moved_to",
    "ducked_into": "moved_to",
    "vanished_into": "moved_to",
    "moved_to": "moved_to",

    # Origin
    "came_from": "came_from",
    "from": "came_from",
    "from_diner": "came_from",
    "was_from": "came_from",

    # Possession
    "has": "has_object",
    "had": "has_object",
    "carried": "has_object",
    "held": "has_object",
    "holding": "has_object",
    "gripping": "has_object",
    "wore": "has_object",
    "had_collar": "has_object",
    "had_cover": "has_object",
    "has_cover": "has_object",
    "had_handle": "has_object",
    "has_handle": "has_object",
    "had_key": "has_object",
    "had_receipt": "has_object",
    "still_had": "has_object",
    "had_been_in": "located_at",
    "shopkeeper_has": "has_object",
    "has_object": "has_object",
    "left_umbrella": "has_object",

    # Attributes & markings
    "has_attribute": "has_attribute",
    "engraved_with": "has_attribute",
    "marked_with": "has_attribute",
    "initials": "has_attribute",
    "has_notches": "has_attribute",
    "collar_color": "has_attribute",
    "has_penchant_for": "has_attribute",
    "has_been_dry_for": "has_attribute",
    "was_dry_for": "has_attribute",
    "was_heavy": "has_attribute",

    # Communication
    "communicated": "communicated",
    "whispered": "communicated",
    "stated": "communicated",
    "replied": "communicated",
    "chuckled": "communicated",
    "addressed": "communicated",
    "mentioned_by": "communicated",
    "asked": "asked_about",
    "asked_about": "asked_about",

    # Instructions & intentions
    "instructed_to": "instructed_to",
    "instructed_to_meet_under": "instructed_to",
    "told_to_hide": "instructed_to",
    "told_to_hide_in": "instructed_to",
    "told_to_hide_medallion": "instructed_to",
    "told_to_meet": "instructed_to",
    "was_to_meet": "instructed_to",
    "was_there_to_meet": "instructed_to",
    "contact_for": "instructed_to",
    "purpose_in_sector_7": "instructed_to",

    # Knowledge & cognition
    "knows_about": "knows_about",
    "knows_name_of": "knows_about",
    "had_information_about": "knows_about",
    "supposedly_had_information_about": "knows_about",
    "explained_knowledge_by": "knows_about",
    "realized": "knows_about",
    "realized_he_had": "knows_about",
    "realized_receipt_was_missing": "knows_about",
    "remembered": "knows_about",
    "remembered_first_apartment_room": "knows_about",
    "shopkeeper_likes": "knows_about",

    # Measurement
    "measured_as": "measured_as",
    "cost": "measured_as",
    "arrival_time": "measured_as",
    "humidity": "measured_as",
    "humidity_contrast": "measured_as",
    "time_was": "measured_as",
    "showed_time": "measured_as",
    "formula": "measured_as",
    "calculated": "measured_as",
    "calculated_code": "measured_as",

    # Giving & receiving
    "gave_to": "gave_to",
    "handed": "gave_to",
    "fed": "gave_to",
    "fed_with": "gave_to",
    "tucked": "gave_to",
    "tucked_medallion_behind": "gave_to",
    "turned_lens_toward": "gave_to",

    "received_from": "received_from",
    "had_receipt_for": "received_from",
    "dropped_receipt_when": "occurred_at",
    "must_have_dropped": "saw",
    "must_have_dropped_receipt_when": "occurred_at",

    # Events
    "occurred_at": "occurred_at",
    "happened_on": "occurred_at",
    "for_meal": "occurred_at",

    # Perception
    "saw": "saw",
    "heard": "saw",
    "looked_up_at": "saw",
    "eyes_darting_to": "saw",
    "pointed_to": "saw",
    "pointing_to": "saw",
    "indicated_direction": "saw",

    # Misc
    "first_apartment_room": "located_at",
    "needed_to_destroy": "instructed_to",
    "needed_to_save": "instructed_to",
    "pockets_felt": "saw",
}


def canonicalize_relation(granular_rel: str) -> str:
    """Map a granular relation to its canonical form.

    Returns the canonical relation if a mapping exists, otherwise
    returns the original relation unchanged.
    """
    return MANUAL_MAPPING.get(granular_rel, granular_rel)


def get_canonical_vocabulary() -> list[str]:
    """Return the list of canonical relation names."""
    return list(CANONICAL_RELATIONS.keys())


def build_constrained_extraction_prompt(canonical_rels: dict | None = None) -> str:
    """Build an extraction prompt that constrains to canonical relations."""
    rels = canonical_rels or CANONICAL_RELATIONS
    rel_list = "\n".join(
        f"  - {name}: {info['desc']}"
        for name, info in rels.items()
    )
    return f"""You are a precise knowledge extractor. Extract ALL explicit factual triples from the text below.

RULES:
- You MUST choose a relation from the following canonical list. Do NOT invent new relation names.
- Each relation MUST be one of these exact snake_case labels:
{rel_list}
- Pick the CLOSEST matching relation from the list above for each fact.
- Each triple captures ONE atomic fact
- Only extract facts explicitly stated or directly implied by the text
- Extract every fact you can find — be thorough

Output a JSON array of objects with: subject, relation, object, confidence (float 0-1).

Text:
{{text}}

JSON array:"""


def build_constrained_enrichment_prompt(canonical_rels: dict | None = None) -> str:
    """Build an enrichment prompt that constrains to canonical relations."""
    rels = canonical_rels or CANONICAL_RELATIONS
    rel_list = "\n".join(
        f"  - {name}: {info['desc']}"
        for name, info in rels.items()
    )
    return f"""You are a knowledge enrichment specialist.
Below is a text and the explicit facts already extracted from it.

Find facts that were MISSED, IMPLIED, or can be DERIVED by chaining the explicit facts.
- You MUST choose a relation from the following canonical list. Do NOT invent new relation names.
- Each relation MUST be one of these exact snake_case labels:
{rel_list}
- Do NOT repeat already extracted facts
- Derived facts should chain at most 2-3 existing facts
- For inferred/derived facts, set confidence to 0.7-0.9

Output a JSON array of objects with: subject, relation, object, confidence.

Text:
{{text}}

Already extracted facts:
{{existing}}

Additional JSON array:"""

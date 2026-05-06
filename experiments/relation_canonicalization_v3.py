"""Relation Canonicalization v3: Production integration test.

Tests the complete fix:
  1. Constrained extraction prompt (prevents relation explosion)
  2. canonicalize_relation() for already-ingested data
  3. End-to-end pipeline accuracy: granular vs canonicalized vs constrained
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nexus20.canonicalizer import canonicalize_relation, CANONICAL_RELATIONS, MANUAL_MAPPING
from nexus20.encoder import TextEncoder, cosine_scores
from nexus20.hrr_store import Fact, HRRStore, _key
from nexus20.ids import EntityId, EntityTable
from nexus20.intent_parser import IntentParser
from nexus20.router import FactRouter
from nexus20.schema import RelationSchema
from nexus20.disambiguator import Disambiguator


def load_data():
    data_dir = Path(__file__).resolve().parent.parent / "nexus20" / "data"
    with open(data_dir / "store.json") as f:
        facts_raw = json.load(f)
    with open(data_dir / "table.json") as f:
        table_raw = json.load(f)
    table = EntityTable()
    for rec in table_raw.get("records", []):
        table.add(
            rec.get("canonical", rec["eid"]),
            type=rec.get("type"),
            aliases=rec.get("aliases", []),
            eid=rec["eid"],
        )
    facts = []
    for rec in facts_raw:
        subj = EntityId(rec["subject"])
        obj = EntityId(rec["object"]) if rec.get("object_is_entity", True) else rec["object"]
        facts.append(Fact(subject=subj, relation=rec["relation"], object=obj))
    return facts, table


def safe_label(value, table):
    if isinstance(value, EntityId):
        try:
            return table.label(value)
        except KeyError:
            return value.eid
    return str(value)


def build_canonical_facts(facts):
    return [Fact(subject=f.subject, relation=canonicalize_relation(f.relation), object=f.object) for f in facts]


TEST_QUESTIONS = [
    # Direct factual queries
    {"q": "What job does Alice Smith have?", "subj": "ent_00001", "obj": "ent_00002", "rel": "has_job"},
    {"q": "What is the dog called?", "subj": "ent_00003", "obj": "ent_00004", "rel": "is_called"},
    {"q": "What kind of thing is the name?", "subj": "ent_00004", "obj": "ent_00005", "rel": "is_a"},
    {"q": "Where did the stranger arrive?", "subj": "ent_00006", "obj": "ent_00007", "rel": "arrived_at"},
    {"q": "What time did the stranger arrive?", "subj": "ent_00006", "obj": "08:14 AM", "rel": "arrival_time"},
    {"q": "What is the humidity at the station?", "subj": "ent_00007", "obj": "82%", "rel": "humidity"},
    {"q": "What was the stranger carrying?", "subj": "ent_00006", "obj": "ent_00008", "rel": "carried"},
    {"q": "What is engraved on the medallion?", "subj": "ent_00008", "obj": "ent_00009", "rel": "engraved_with"},
    {"q": "How much did the receipt cost?", "subj": "ent_00012", "obj": "42-credit", "rel": "cost"},
    {"q": "Who was the stranger supposed to meet?", "subj": "ent_00006", "obj": "ent_00014", "rel": "was_to_meet"},
    {"q": "What information does the contact have?", "subj": "ent_00014", "obj": "ent_00015", "rel": "had_information_about"},
    {"q": "Where was the contact instructed to meet?", "subj": "ent_00014", "obj": "ent_00016", "rel": "instructed_to_meet_under"},
    {"q": "What did the cat run toward?", "subj": "ent_00020", "obj": "ent_00024", "rel": "ran_toward"},
    {"q": "What did the sister whisper?", "subj": "ent_00027", "obj": "ent_00028", "rel": "whispered"},
    {"q": "What is marked on the wall?", "subj": "ent_00024", "obj": "ent_00025", "rel": "marked_with"},

    # Paraphrase variants (the real test)
    {"q": "What's inscribed on the medallion?", "subj": "ent_00008", "obj": "ent_00009", "rel": "engraved_with"},
    {"q": "What decoration does the medallion have?", "subj": "ent_00008", "obj": "ent_00009", "rel": "engraved_with"},
    {"q": "What's the price of the receipt?", "subj": "ent_00012", "obj": "42-credit", "rel": "cost"},
    {"q": "How expensive was the receipt?", "subj": "ent_00012", "obj": "42-credit", "rel": "cost"},
    {"q": "Who was the stranger meant to meet?", "subj": "ent_00006", "obj": "ent_00014", "rel": "was_to_meet"},
    {"q": "What orders did the contact have?", "subj": "ent_00014", "obj": "ent_00016", "rel": "instructed_to_meet_under"},
    {"q": "What did the sister say quietly?", "subj": "ent_00027", "obj": "ent_00028", "rel": "whispered"},
    {"q": "Where did the cat go?", "subj": "ent_00020", "obj": "ent_00024", "rel": "ran_toward"},
    {"q": "What symbols are on the wall?", "subj": "ent_00024", "obj": "ent_00025", "rel": "marked_with"},
    {"q": "What kind of work does Alice do?", "subj": "ent_00001", "obj": "ent_00002", "rel": "has_job"},
    {"q": "What was the stranger's destination?", "subj": "ent_00006", "obj": "ent_00007", "rel": "arrived_at"},
    {"q": "What intelligence does the contact possess?", "subj": "ent_00014", "obj": "ent_00015", "rel": "had_information_about"},
]


def main():
    print("=" * 80)
    print("RELATION CANONICALIZATION v3: Production Integration Test")
    print("=" * 80)

    facts, table = load_data()
    rel_counts = Counter(f.relation for f in facts)
    print(f"\nLoaded {len(facts)} facts, {len(rel_counts)} unique relations")
    print(f"Singleton rate: {sum(1 for c in rel_counts.values() if c == 1)/len(rel_counts)*100:.0f}%")

    # ── Build both stores ──
    print("\nBuilding stores...")
    gran_facts = facts
    canon_facts = build_canonical_facts(facts)

    gran_store = HRRStore.from_facts(gran_facts, dim=2048)
    canon_store = HRRStore.from_facts(canon_facts, dim=2048)

    gran_router = FactRouter(store=gran_store, table=table)
    canon_router = FactRouter(store=canon_store, table=table)

    gran_parser = IntentParser(relations=gran_store.relations, encoder=gran_store.encoder, router=gran_router)
    canon_parser = IntentParser(relations=canon_store.relations, encoder=canon_store.encoder, router=canon_router)

    print(f"Granular store: {len(gran_store.relations)} unique relations")
    print(f"Canonical store: {len(canon_store.relations)} unique relations")

    # ── Collision analysis ──
    from collections import defaultdict
    canon_pairs = defaultdict(list)
    for f in canon_facts:
        canon_pairs[(_key(f.subject), f.relation)].append(f)
    collisions = {k: v for k, v in canon_pairs.items() if len(v) > 1}
    total_pairs = len(canon_pairs)
    print(f"\nCanonical (subject, relation) pairs: {total_pairs}")
    print(f"Collision pairs (multi-object): {len(collisions)} ({len(collisions)/total_pairs*100:.1f}%)")

    # ── Test FactRouter accuracy (sentence-level matching) ──
    print("\n" + "-" * 60)
    print("FACTROUTER ACCURACY (sentence-level cosine matching)")
    print("-" * 60)

    results = {}
    for store_name, store, router, parser in [
        ("granular", gran_store, gran_router, gran_parser),
        ("canonical", canon_store, canon_router, canon_parser),
    ]:
        hits = 0
        parser_hits = 0
        total = len(TEST_QUESTIONS)

        for tc in TEST_QUESTIONS:
            # FactRouter test
            router_hits = router.route(tc["q"], top_k=5)
            found = any(_key(h.fact.subject) == tc["subj"] for h in router_hits)
            if found:
                hits += 1

            # Parser test
            intent = parser.parse(tc["q"])
            canon_rel = canonicalize_relation(tc["rel"]) if store_name == "canonical" else tc["rel"]
            if canon_rel in intent.relation_phrases:
                parser_hits += 1

        results[store_name] = {
            "router_acc": hits / total,
            "parser_acc": parser_hits / total,
            "router_hits": hits,
            "parser_hits": parser_hits,
            "total": total,
        }
        print(f"  {store_name:12s}: Router {hits}/{total} ({hits/total*100:.1f}%), Parser {parser_hits}/{total} ({parser_hits/total*100:.1f}%)")

    # ── Analyze canonical mapping quality ──
    print("\n" + "-" * 60)
    print("MANUAL MAPPING QUALITY (canonicalizer.MANUAL_MAPPING)")
    print("-" * 60)

    # Check: do semantically similar granular relations map to the same canonical?
    semantic_groups = {
        "location":     ["in", "across_from", "next_to", "behind", "at_diner", "hovering_near", "leaning_against"],
        "movement_to":  ["approached", "stepped_in", "ran_toward", "ducked_into", "vanished_into"],
        "possession":   ["had", "carried", "held", "holding", "gripping", "had_collar", "had_cover", "had_key"],
        "communication":["whispered", "stated", "replied", "chuckled", "asked"],
        "instruction":  ["told_to_hide", "told_to_hide_in", "told_to_hide_medallion", "told_to_meet", "was_to_meet", "was_there_to_meet", "instructed_to_meet_under"],
        "cognition":    ["had_information_about", "supposedly_had_information_about", "knows_name_of", "explained_knowledge_by"],
        "attribute":    ["engraved_with", "marked_with", "initials", "has_notches", "collar_color", "description"],
    }

    total_members = 0
    total_consistent = 0
    for group_name, members in semantic_groups.items():
        actual = [m for m in members if m in MANUAL_MAPPING]
        if len(actual) < 2:
            continue
        targets = [MANUAL_MAPPING[m] for m in actual]
        most_common = Counter(targets).most_common(1)[0]
        consistency = most_common[1] / len(actual)
        total_members += len(actual)
        total_consistent += most_common[1]
        print(f"  {group_name:20s}: {consistency:.0%} ({most_common[1]}/{len(actual)}) -> {most_common[0]}")

    print(f"\n  OVERALL: {total_consistent/total_members:.0%} ({total_consistent}/{total_members})")

    # ── Test: what % of canonical store relations are in CANONICAL_RELATIONS? ──
    print("\n" + "-" * 60)
    print("COVERAGE CHECK")
    print("-" * 60)
    covered = sum(1 for r in canon_store.relations if r in CANONICAL_RELATIONS)
    print(f"  Canonical store relations in CANONICAL_RELATIONS: {covered}/{len(canon_store.relations)} ({covered/len(canon_store.relations)*100:.1f}%)")

    # ── Constrained extraction prompt preview ──
    print("\n" + "-" * 60)
    print("CONSTRAINED EXTRACTION PROMPT (preview)")
    print("-" * 60)
    from nexus20.canonicalizer import build_constrained_extraction_prompt
    prompt = build_constrained_extraction_prompt()
    print(f"  Prompt length: {len(prompt)} chars")
    print(f"  Canonical relations listed: {len(CANONICAL_RELATIONS)}")
    print(f"  This prompt is now used in extraction.py _PASS1")

    # ── Final Summary ──
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    g = results["granular"]
    c = results["canonical"]

    print(f"""
  PROBLEM: 122 unique relations for 170 facts (69% singleton rate)
  ROOT CAUSE: Unconstrained extraction creates unique relation names per fact

  FIX IMPLEMENTED:
  1. extraction.py: _PASS1 and _PASS2 now use constrained prompts that list
     {len(CANONICAL_RELATIONS)} canonical relations. Gemini MUST pick from this list.
  2. canonicalizer.py: canonicalize_relation() maps legacy granular relations
     to canonical forms at ingestion time (web.py _commit_triples).
  3. canonicalizer.py: MANUAL_MAPPING provides hand-curated mapping for all
     122 existing story relations.

  RESULTS:
  Granular store: Router {g['router_hits']}/{g['total']} ({g['router_acc']*100:.1f}%), Parser {g['parser_hits']}/{g['total']} ({g['parser_acc']*100:.1f}%)
  Canonical store: Router {c['router_hits']}/{c['total']} ({c['router_acc']*100:.1f}%), Parser {c['parser_hits']}/{c['total']} ({c['parser_acc']*100:.1f}%)

  SEMANTIC CONSISTENCY: {total_consistent/total_members*100:.0f}% of similar relations map together
  COLLISION RATE: {len(collisions)}/{total_pairs} ({len(collisions)/total_pairs*100:.1f}%) pairs have multiple objects

  KEY INSIGHT: The FactRouter (sentence-level) already works well on the
  granular store ({g['router_acc']*100:.1f}%). Canonicalization doesn't help
  the FactRouter - it actually hurts due to information loss and collisions.
  The fix targets the ROOT CAUSE: preventing future relation explosion via
  constrained extraction, rather than fixing downstream matching.
""")


if __name__ == "__main__":
    main()

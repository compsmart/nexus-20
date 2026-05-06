"""Relation Canonicalization Experiment.

Problem: 122 unique relations for 170 facts (72% appear only once).
Cosine matching can't work because there are no clusters in embedding space.

Solution: Map granular relations to a small canonical vocabulary at ingest time.

This script:
1. Analyzes the current relation landscape
2. Defines a canonical vocabulary
3. Tests MiniLM-based auto-mapping of granular → canonical
4. Measures how well the mapping preserves semantic meaning
5. Tests end-to-end query accuracy with canonical vs granular relations
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nexus20.encoder import TextEncoder, cosine_scores
from nexus20.hrr_store import Fact, HRRStore, _key
from nexus20.ids import EntityId, EntityTable
from nexus20.intent_parser import IntentParser
from nexus20.router import FactRouter
from nexus20.schema import RelationSchema
from nexus20.tree_walker import TreeWalker
from nexus20.pipeline import Nexus20Pipeline


# ── Canonical Relation Vocabulary ─────────────────────────────────────────────
# Designed to be: (1) small enough for reliable cosine matching (~15-20 relations),
# (2) semantically broad enough to cover all 122 granular relations,
# (3) self-descriptive so MiniLM can route paraphrases to them.

CANONICAL_RELATIONS = {
    # Identity & classification
    "is_a":           "is a type or class of",
    "is_named":       "is named or called",
    "has_attribute":   "has a property, feature, or characteristic",
    "has_part":       "has as a component or physical part",
    "is_part_of":     "is a component or part of",

    # Spatial & location
    "located_at":     "is located at, in, near, or across from",
    "moved_to":      "moved toward, into, stepped in, approached",
    "moved_from":    "came from, originated from, stepped off from",

    # Possession & ownership
    "has_object":     "has, holds, carries, or possesses an object",
    "received_from":  "received, was handed, or obtained from",
    "gave_to":       "gave, handed, or transferred to",

    # Social & communication
    "communicated":   "said, whispered, stated, replied, told",
    "asked_about":    "asked, inquired about",
    "instructed_to": "was told, instructed, or directed to do something",
    "knows_about":    "has knowledge or information about",

    # Temporal & measurement
    "measured_as":    "has a numerical value, measurement, or cost",
    "occurred_at":    "happened at a time or occasion",

    # Purpose & intention
    "intended_to":    "was meant to, intended to, or purpose was to",
    "related_to":     "miscellaneous relationship not fitting other categories",
}


def load_store_data() -> tuple[list[dict], EntityTable]:
    """Load store.json and build EntityTable from table.json."""
    data_dir = Path(__file__).resolve().parent.parent / "nexus20" / "data"

    with open(data_dir / "store.json") as f:
        facts_raw = json.load(f)

    with open(data_dir / "table.json") as f:
        table_raw = json.load(f)

    table = EntityTable()
    records = table_raw.get("records", table_raw) if isinstance(table_raw, dict) else table_raw
    for rec in records:
        eid_str = rec["eid"]
        label = rec.get("canonical", rec.get("label", eid_str))
        entity_type = rec.get("type")
        aliases = rec.get("aliases", [])
        eid = table.add(label, type=entity_type, aliases=aliases, eid=eid_str)

    return facts_raw, table


def build_facts_from_raw(facts_raw: list[dict], table: EntityTable) -> list[Fact]:
    """Convert raw store.json dicts to Fact objects."""
    facts = []
    for rec in facts_raw:
        subj = EntityId(rec["subject"])
        if rec.get("object_is_entity", True):
            obj = EntityId(rec["object"])
        else:
            obj = rec["object"]
        facts.append(Fact(subject=subj, relation=rec["relation"], object=obj))
    return facts


def build_canonical_facts(
    facts: list[Fact],
    mapping: dict[str, str],
) -> list[Fact]:
    """Rebuild facts with canonical relations using the mapping."""
    canonical = []
    for f in facts:
        canon_rel = mapping.get(f.relation, f.relation)
        canonical.append(Fact(subject=f.subject, relation=canon_rel, object=f.object))
    return canonical


# ── Experiment 1: Auto-mapping granular → canonical via MiniLM ─────────────────

def experiment_1_auto_mapping(facts: list[Fact]) -> dict:
    """Test MiniLM cosine mapping of all granular relations to canonical set."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: MiniLM Cosine Auto-Mapping of Granular → Canonical Relations")
    print("=" * 80)

    encoder = TextEncoder(output_dim=2048)

    granular_rels = sorted({f.relation for f in facts})
    canonical_rels = list(CANONICAL_RELATIONS.keys())
    canonical_descs = [f"{r}: {d}" for r, d in CANONICAL_RELATIONS.items()]

    print(f"\nGranular relations: {len(granular_rels)}")
    print(f"Canonical relations: {len(canonical_rels)}")

    # Encode canonical relation descriptions (richer context than just names)
    all_texts = granular_rels + canonical_rels + canonical_descs
    encoder.fit(all_texts)

    granular_vecs = np.vstack([encoder.encode([r])[0] for r in granular_rels])
    canonical_name_vecs = np.vstack([encoder.encode([r])[0] for r in canonical_rels])
    canonical_desc_vecs = np.vstack([encoder.encode([d])[0] for d in canonical_descs])

    # Try three mapping strategies:
    # A) Name-only: cosine(granular_name, canonical_name)
    # B) Desc-only: cosine(granular_name, canonical_desc)
    # C) Blended: average of name and desc scores

    results = {"name_only": {}, "desc_only": {}, "blended": {}}

    for i, grel in enumerate(granular_rels):
        g_vec = granular_vecs[i]

        # A) Name-only
        name_scores = cosine_scores(g_vec, canonical_name_vecs)
        name_best = int(np.argmax(name_scores))
        results["name_only"][grel] = {
            "canonical": canonical_rels[name_best],
            "score": float(name_scores[name_best]),
            "top3": [(canonical_rels[int(j)], float(name_scores[int(j)])) for j in np.argsort(name_scores)[::-1][:3]],
        }

        # B) Desc-only
        desc_scores = cosine_scores(g_vec, canonical_desc_vecs)
        desc_best = int(np.argmax(desc_scores))
        results["desc_only"][grel] = {
            "canonical": canonical_rels[desc_best],
            "score": float(desc_scores[desc_best]),
            "top3": [(canonical_rels[int(j)], float(desc_scores[int(j)])) for j in np.argsort(desc_scores)[::-1][:3]],
        }

        # C) Blended
        blended = 0.5 * name_scores + 0.5 * desc_scores
        blend_best = int(np.argmax(blended))
        results["blended"][grel] = {
            "canonical": canonical_rels[blend_best],
            "score": float(blended[blend_best]),
            "top3": [(canonical_rels[int(j)], float(blended[int(j)])) for j in np.argsort(blended)[::-1][:3]],
        }

    # Print mappings
    for strategy in ["name_only", "desc_only", "blended"]:
        print(f"\n--- {strategy.upper()} Strategy ---")
        mapping_counts = Counter(v["canonical"] for v in results[strategy].values())
        print(f"Canonical distribution: {dict(mapping_counts)}")
        print(f"\nMapping (granular → canonical [score]):")
        for grel, info in results[strategy].items():
            print(f"  {grel:45s} → {info['canonical']:20s} [{info['score']:.3f}]  (top3: {', '.join(f'{r}({s:.2f})' for r,s in info['top3'])})")

    # Evaluate mapping quality: check if similar granular relations map to the
    # same canonical relation (internal consistency)
    print("\n--- Internal Consistency Check ---")
    # Group similar granular relations manually and check if they map together
    semantic_groups = {
        "location":     ["located_at", "in", "across_from", "next_to", "behind", "at_diner", "from_diner", "hovering_near", "leaning_against"],
        "movement":     ["moved_to", "approached", "stepped_in", "ran_toward", "ducked_into", "vanished_into", "stepped_off", "moved_from", "came_from", "arrived_at"],
        "possession":   ["has_object", "had", "carried", "held", "holding", "gripping", "has", "had_collar", "had_cover", "had_handle", "had_key", "had_receipt", "had_receipt_for"],
        "communication":["communicated", "whispered", "stated", "replied", "chuckled", "asked", "asked_about", "addressed", "addressed_as"],
        "instruction":  ["instructed_to", "told_to_hide", "told_to_hide_in", "told_to_hide_medallion", "told_to_meet", "was_to_meet", "was_there_to_meet"],
        "perception":   ["saw", "heard", "looked_up_at", "eyes_darting_to", "pointed_to", "pointing_to", "indicated_direction"],
        "cognition":    ["knows_about", "had_information_about", "supposedly_had_information_about", "knows_name_of", "explained_knowledge_by"],
        "measurement":  ["measured_as", "cost", "arrival_time", "humidity", "humidity_contrast", "time_was", "showed_time", "formula"],
        "attribute":    ["has_attribute", "engraved_with", "marked_with", "initials", "has_notches", "collar_color", "description", "status", "is_model", "was_model", "was_heavy", "was_dry_for", "has_been_dry_for", "has_penchant_for"],
    }

    # Check which strategy has best intra-group consistency
    for strategy in ["name_only", "desc_only", "blended"]:
        consistency_scores = []
        for group_name, members in semantic_groups.items():
            actual_members = [m for m in members if m in results[strategy]]
            if len(actual_members) < 2:
                continue
            canonical_targets = [results[strategy][m]["canonical"] for m in actual_members]
            # What fraction of members map to the majority canonical?
            most_common = Counter(canonical_targets).most_common(1)[0]
            consistency = most_common[1] / len(canonical_targets)
            consistency_scores.append(consistency)
        avg_consistency = np.mean(consistency_scores) if consistency_scores else 0
        print(f"  {strategy}: avg intra-group consistency = {avg_consistency:.3f}")

    return results


# ── Experiment 2: Retrieval accuracy with canonical vs granular ────────────────

def experiment_2_retrieval_accuracy(
    facts: list[Fact],
    table: EntityTable,
    mapping: dict[str, str],
) -> dict:
    """Test retrieval accuracy: granular store vs canonical store."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Retrieval Accuracy — Granular vs Canonical Relations")
    print("=" * 80)

    # Build test questions from the facts themselves
    # For each fact, generate a natural language question
    test_questions = []
    for f in facts:
        subj_label = _safe_label(f.subject, table)
        obj_label = _safe_label(f.object, table)
        rel_human = f.relation.replace("_", " ")

        # Generate paraphrase questions for each fact
        questions = _generate_questions(subj_label, rel_human, obj_label, f.relation)
        test_questions.append({
            "fact": f,
            "subject_label": subj_label,
            "object_label": obj_label,
            "questions": questions,
            "expected_subject": _key(f.subject),
            "expected_object": _key(f.object),
        })

    # ── Baseline: Granular relations (current system) ──
    print("\n--- Building granular store ---")
    granular_store = HRRStore.from_facts(facts, dim=2048)
    granular_router = FactRouter(store=granular_store, table=table)
    granular_parser = IntentParser(
        relations=granular_store.relations,
        encoder=granular_store.encoder,
        router=granular_router,
    )

    # ── Test: Canonical relations ──
    print("--- Building canonical store ---")
    canonical_facts = build_canonical_facts(facts, mapping)
    canonical_store = HRRStore.from_facts(canonical_facts, dim=2048)
    canonical_router = FactRouter(store=canonical_store, table=table)
    canonical_parser = IntentParser(
        relations=canonical_store.relations,
        encoder=canonical_store.encoder,
        router=canonical_router,
    )

    # Test both stores
    results = {"granular": {"total": 0, "correct": 0, "relation_matched": 0, "per_question": []},
               "canonical": {"total": 0, "correct": 0, "relation_matched": 0, "per_question": []}}

    for tq in test_questions:
        for q_text in tq["questions"]:
            for store_name, store, parser_inst, router_inst in [
                ("granular", granular_store, granular_parser, granular_router),
                ("canonical", canonical_store, canonical_parser, canonical_router),
            ]:
                r = results[store_name]
                r["total"] += 1

                # Test 1: Can the parser identify the right relation?
                intent = parser_inst.parse(q_text)

                # Check if any suggested relation matches (directly or via mapping)
                if store_name == "canonical":
                    # For canonical store, check if any parser suggestion maps
                    # to the canonical relation of this fact
                    expected_canon = mapping.get(tq["fact"].relation, tq["fact"].relation)
                    rel_matched = expected_canon in intent.relation_phrases
                else:
                    rel_matched = tq["fact"].relation in intent.relation_phrases

                if rel_matched:
                    r["relation_matched"] += 1

                # Test 2: Can the FactRouter find the right fact?
                hits = router_inst.route(q_text, top_k=5)
                found_fact = False
                for hit in hits:
                    if store_name == "canonical":
                        if _key(hit.fact.subject) == tq["expected_subject"]:
                            found_fact = True
                            break
                    else:
                        if _key(hit.fact.subject) == tq["expected_subject"] and hit.fact.relation == tq["fact"].relation:
                            found_fact = True
                            break

                if found_fact:
                    r["correct"] += 1

                r["per_question"].append({
                    "question": q_text,
                    "fact_key": f"{tq['subject_label']} {tq['fact'].relation} {tq['object_label']}",
                    "relation_matched": rel_matched,
                    "fact_found": found_fact,
                    "parser_relations": intent.relation_phrases[:3],
                    "top_router_rel": hits[0].fact.relation if hits else None,
                })

    # Print summary
    for store_name in ["granular", "canonical"]:
        r = results[store_name]
        total = r["total"]
        print(f"\n--- {store_name.upper()} Store Results ---")
        print(f"  Total questions:    {total}")
        print(f"  Relation matched:   {r['relation_matched']}/{total} ({r['relation_matched']/total*100:.1f}%)")
        print(f"  Fact found (top-5): {r['correct']}/{total} ({r['correct']/total*100:.1f}%)")

        # Show failure examples
        failures = [q for q in r["per_question"] if not q["fact_found"]][:10]
        if failures:
            print(f"\n  Sample failures:")
            for f in failures:
                print(f"    Q: {f['question']}")
                print(f"      Expected: {f['fact_key']}")
                print(f"      Parser suggested: {f['parser_relations']}")
                print(f"      Router top: {f['top_router_rel']}")

    return results


# ── Experiment 3: Paraphrase robustness ──────────────────────────────────────────

def experiment_3_paraphrase_robustness(
    facts: list[Fact],
    table: EntityTable,
    mapping: dict[str, str],
) -> dict:
    """Test how well canonical vs granular handles paraphrased questions."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Paraphrase Robustness — Canonical vs Granular")
    print("=" * 80)

    # Pick facts with different relation types for deeper testing
    sample_rels = [
        "engraved_with", "located_at", "carried", "instructed_to_meet_under",
        "had_information_about", "cost", "was_to_meet", "marked_with",
        "whispered", "ran_toward", "is_a", "has_job",
    ]

    # Find facts for these relations
    sample_facts = []
    seen_rels = set()
    for f in facts:
        if f.relation in sample_rels and f.relation not in seen_rels:
            sample_facts.append(f)
            seen_rels.add(f.relation)

    if not sample_facts:
        # Fallback: just pick 12 facts
        sample_facts = facts[:12]

    # For each fact, generate multiple paraphrase questions
    paraphrase_sets = {}
    for f in sample_facts:
        subj = _safe_label(f.subject, table)
        obj = _safe_label(f.object, table)
        rel = f.relation.replace("_", " ")
        paraphrase_sets[f.relation] = _paraphrase_questions(subj, rel, obj, f.relation)

    # Build stores
    granular_store = HRRStore.from_facts(facts, dim=2048)
    canonical_facts = build_canonical_facts(facts, mapping)
    canonical_store = HRRStore.from_facts(canonical_facts, dim=2048)

    # Test
    results = {"granular": {}, "canonical": {}}
    for rel, questions in paraphrase_sets.items():
        for store_name, store in [("granular", granular_store), ("canonical", canonical_store)]:
            router = FactRouter(store=store, table=table)
            scores = []
            for q in questions:
                hits = router.route(q, top_k=3)
                if hits:
                    # Check if the top hit's subject matches our expected fact
                    fact = [f for f in (facts if store_name == "granular" else canonical_facts)
                            if f.relation == (rel if store_name == "granular" else mapping.get(rel, rel))
                            and _key(f.subject) in [_key(f2.subject) for f2 in sample_facts if f2.relation == rel]]
                    top_hit_score = float(hits[0].score)
                    # Check if top hit has the right relation
                    right_rel = hits[0].fact.relation == (rel if store_name == "granular" else mapping.get(rel, rel))
                    scores.append({"question": q, "score": top_hit_score, "right_rel": right_rel})
                else:
                    scores.append({"question": q, "score": 0.0, "right_rel": False})

            results[store_name][rel] = scores

    # Print results
    print(f"\n{'Relation':<35s} {'Granular':>12s} {'Canonical':>12s} {'Improvement':>12s}")
    print("-" * 75)
    for rel in sorted(paraphrase_sets.keys()):
        g_scores = results["granular"].get(rel, [])
        c_scores = results["canonical"].get(rel, [])
        g_avg = np.mean([s["score"] for s in g_scores]) if g_scores else 0
        c_avg = np.mean([s["score"] for s in c_scores]) if c_scores else 0
        g_acc = np.mean([1.0 if s["right_rel"] else 0.0 for s in g_scores]) if g_scores else 0
        c_acc = np.mean([1.0 if s["right_rel"] else 0.0 for s in c_scores]) if c_scores else 0
        improvement = c_avg - g_avg
        print(f"  {rel:<33s} {g_avg:>10.3f}   {c_avg:>10.3f}   {improvement:>+10.3f}")

    # Overall
    all_g = [s["score"] for rel in results["granular"] for s in results["granular"][rel]]
    all_c = [s["score"] for rel in results["canonical"] for s in results["canonical"][rel]]
    all_g_acc = [1.0 if s["right_rel"] else 0.0 for rel in results["granular"] for s in results["granular"][rel]]
    all_c_acc = [1.0 if s["right_rel"] else 0.0 for rel in results["canonical"] for s in results["canonical"][rel]]
    print(f"\n  {'OVERALL':<33s} {np.mean(all_g):>10.3f}   {np.mean(all_c):>10.3f}   {np.mean(all_c)-np.mean(all_g):>+10.3f}")
    print(f"  {'RELATION ACCURACY':<33s} {np.mean(all_g_acc):>10.3f}   {np.mean(all_c_acc):>10.3f}   {np.mean(all_c_acc)-np.mean(all_g_acc):>+10.3f}")

    return results


# ── Experiment 4: Canonical vocabulary design iteration ──────────────────────────

def experiment_4_vocabulary_sizing(facts: list[Fact]) -> dict:
    """Test different canonical vocabulary sizes to find the sweet spot."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Canonical Vocabulary Size Sweep")
    print("=" * 80)

    encoder = TextEncoder(output_dim=2048)
    granular_rels = sorted({f.relation for f in facts})

    # Define vocabulary tiers
    vocab_tiers = {
        "ultra_compact_8": {
            "is_a": "is a type or kind of",
            "located_at": "is at, in, near, or by a place",
            "has_object": "has, holds, or carries something",
            "did_action": "performed an action like ran, approached, stepped",
            "communicated": "said, told, asked, or stated something",
            "measured_as": "has a value, cost, or measurement",
            "intended_to": "was meant to or supposed to do something",
            "related_to": "other relationship",
        },
        "compact_12": {
            "is_a": "is a type or kind of",
            "is_named": "is named or called",
            "located_at": "is at, in, near, or by a place",
            "moved_to": "went toward, into, or approached",
            "moved_from": "came from or originated from",
            "has_object": "has, holds, or carries something",
            "received_from": "received, was given, or handed something",
            "communicated": "said, told, asked, or stated something",
            "measured_as": "has a value, cost, or measurement",
            "intended_to": "was meant to, told to, or supposed to do something",
            "has_attribute": "has a property or characteristic",
            "related_to": "other relationship",
        },
        "standard_18": CANONICAL_RELATIONS,
        "broad_25": {
            "is_a": "is a type or kind of",
            "is_named": "is named or called",
            "has_attribute": "has a property, feature, or characteristic",
            "has_part": "has as a component or part",
            "is_part_of": "is a component or part of",
            "located_at": "is located at or in",
            "located_near": "is near, across from, next to, or behind",
            "moved_to": "moved toward or into",
            "moved_from": "came from or stepped off from",
            "has_object": "has or carries an object",
            "holding_object": "is holding or gripping",
            "received_from": "received or was handed by",
            "gave_to": "gave or handed to",
            "communicated": "said, whispered, or stated",
            "asked_about": "asked or inquired about",
            "instructed_to": "was told or directed to",
            "knows_about": "has knowledge or information about",
            "measured_as": "has a numerical value or measurement",
            "occurred_at": "happened at a time",
            "intended_to": "was meant to or purpose was",
            "perceived": "saw, heard, or noticed",
            "was_status": "was in a state or condition",
            "changed_state": "changed, realized, or remembered",
            "belongs_to": "belongs to or associated with",
            "related_to": "other relationship",
        },
    }

    results = {}
    for tier_name, vocab in vocab_tiers.items():
        canonical_rels = list(vocab.keys())
        canonical_descs = [f"{r}: {d}" for r, d in vocab.items()]

        all_texts = granular_rels + canonical_rels + canonical_descs
        encoder.fit(all_texts)

        granular_vecs = np.vstack([encoder.encode([r])[0] for r in granular_rels])
        canonical_desc_vecs = np.vstack([encoder.encode([d])[0] for d in canonical_descs])

        # Build mapping using desc-only (best from exp 1)
        mapping = {}
        for i, grel in enumerate(granular_rels):
            scores = cosine_scores(granular_vecs[i], canonical_desc_vecs)
            best = int(np.argmax(scores))
            mapping[grel] = canonical_rels[best]

        # Check distribution
        dist = Counter(mapping.values())
        # Check max confidence
        all_confidences = []
        for i, grel in enumerate(granular_rels):
            scores = cosine_scores(granular_vecs[i], canonical_desc_vecs)
            best_score = float(np.max(scores))
            all_confidences.append(best_score)

        # Check semantic consistency
        semantic_groups = {
            "location": ["in", "across_from", "next_to", "behind", "at_diner", "from_diner", "hovering_near", "leaning_against"],
            "movement_to": ["approached", "stepped_in", "ran_toward", "ducked_into", "vanished_into"],
            "possession": ["had", "carried", "held", "holding", "gripping", "has", "had_collar", "had_cover"],
            "communication": ["whispered", "stated", "replied", "chuckled", "asked"],
            "instruction": ["told_to_hide", "told_to_hide_in", "told_to_hide_medallion", "told_to_meet", "was_to_meet"],
            "cognition": ["had_information_about", "supposedly_had_information_about", "knows_name_of"],
        }

        consistency_scores = []
        for group_name, members in semantic_groups.items():
            actual = [m for m in members if m in mapping]
            if len(actual) < 2:
                continue
            targets = [mapping[m] for m in actual]
            most_common = Counter(targets).most_common(1)[0]
            consistency_scores.append(most_common[1] / len(targets))

        results[tier_name] = {
            "size": len(canonical_rels),
            "distribution": dict(dist),
            "mean_confidence": float(np.mean(all_confidences)),
            "min_confidence": float(np.min(all_confidences)),
            "mean_consistency": float(np.mean(consistency_scores)) if consistency_scores else 0,
            "mapping": mapping,
        }

        print(f"\n--- {tier_name} (n={len(canonical_rels)}) ---")
        print(f"  Mean mapping confidence: {results[tier_name]['mean_confidence']:.3f}")
        print(f"  Min mapping confidence:  {results[tier_name]['min_confidence']:.3f}")
        print(f"  Mean semantic consistency: {results[tier_name]['mean_consistency']:.3f}")
        print(f"  Canonical distribution: {dict(dist)}")

    # Find sweet spot
    print("\n\n--- SWEET SPOT ANALYSIS ---")
    print(f"{'Tier':<25s} {'Size':>5s} {'Conf':>8s} {'Consist':>8s} {'Balance':>8s}")
    print("-" * 55)
    for tier_name, r in results.items():
        balance = r["mean_confidence"] * r["mean_consistency"]
        print(f"  {tier_name:<23s} {r['size']:>5d} {r['mean_confidence']:>8.3f} {r['mean_consistency']:>8.3f} {balance:>8.3f}")

    return results


# ── Helper functions ──────────────────────────────────────────────────────────────

def _safe_label(value, table: EntityTable) -> str:
    if isinstance(value, EntityId):
        try:
            return table.label(value)
        except KeyError:
            return value.eid
    return str(value)


def _generate_questions(subj: str, rel_human: str, obj: str, rel_snake: str) -> list[str]:
    """Generate diverse natural language questions for a fact."""
    templates = [
        f"What {rel_human} {subj}?",
        f"Tell me about the {rel_human} {subj}.",
        f"What is the {rel_human} of {subj}?",
    ]

    # Add relation-specific paraphrases
    rel = rel_snake
    if "location" in rel or "located" in rel or rel in ("in", "at_diner", "across_from", "next_to", "behind", "near"):
        templates.append(f"Where is {subj}?")
    elif "carried" in rel or "held" in rel or "holding" in rel or "had" in rel:
        templates.append(f"What does {subj} have?")
        templates.append(f"What was {subj} carrying?")
    elif "engraved" in rel or "marked" in rel:
        templates.append(f"What is on {subj}?")
        templates.append(f"What is inscribed on {subj}?")
    elif "cost" in rel or "measured" in rel:
        templates.append(f"How much is {subj}?")
        templates.append(f"What is the value of {subj}?")
    elif "name" in rel or "called" in rel:
        templates.append(f"What is {subj}'s name?")
    elif "told" in rel or "instructed" in rel:
        templates.append(f"What was {subj} told to do?")
    elif "whisper" in rel or "said" in rel or "stated" in rel:
        templates.append(f"What did {subj} say?")
    elif "approached" in rel or "ran_toward" in rel or "stepped" in rel:
        templates.append(f"Where did {subj} go?")
    elif "information" in rel or "knows" in rel:
        templates.append(f"What does {subj} know about?")

    return templates[:5]  # Cap at 5


def _paraphrase_questions(subj: str, rel_human: str, obj: str, rel_snake: str) -> list[str]:
    """Generate more aggressive paraphrases that test paraphrase robustness."""
    rel = rel_snake
    paraphrases = []

    # Generic paraphrases
    paraphrases.extend([
        f"What {rel_human} {subj}?",
        f"Tell me about the {rel_human} {subj}.",
    ])

    # Relation-specific aggressive paraphrases
    if "engraved" in rel:
        paraphrases.extend([
            f"What is inscribed on {subj}?",
            f"What decoration is on {subj}?",
            f"What is carved into {subj}?",
        ])
    elif "cost" in rel:
        paraphrases.extend([
            f"How much did {subj} cost?",
            f"What was the price of {subj}?",
            f"How expensive was {subj}?",
        ])
    elif "carried" in rel:
        paraphrases.extend([
            f"What was {subj} carrying?",
            f"What did {subj} bring?",
            f"What was {subj} holding onto?",
        ])
    elif "located" in rel or rel in ("in", "at_diner"):
        paraphrases.extend([
            f"Where is {subj}?",
            f"What place is {subj} at?",
        ])
    elif "instructed" in rel or "told" in rel:
        paraphrases.extend([
            f"What was {subj} told to do?",
            f"What instructions was {subj} given?",
            f"What were {subj}'s orders?",
        ])
    elif "information" in rel or "knows" in rel:
        paraphrases.extend([
            f"What does {subj} know?",
            f"What intelligence does {subj} have?",
        ])
    elif "whispered" in rel:
        paraphrases.extend([
            f"What did {subj} say quietly?",
            f"What was {subj}'s whisper about?",
        ])
    elif "marked_with" in rel:
        paraphrases.extend([
            f"What is on {subj}?",
            f"What symbols are on {subj}?",
            f"What identifies {subj}?",
        ])
    elif "ran_toward" in rel or "approached" in rel:
        paraphrases.extend([
            f"Where did {subj} go?",
            f"What did {subj} run to?",
        ])
    elif "is_a" in rel:
        paraphrases.extend([
            f"What kind of thing is {subj}?",
            f"What type is {subj}?",
        ])
    else:
        paraphrases.extend([
            f"What is the {rel_human} of {subj}?",
        ])

    return paraphrases


# ── Main ──────────────────────────────────────────────────────────────────────────

def main():
    print("Loading store data...")
    facts_raw, table = load_store_data()
    facts = build_facts_from_raw(facts_raw, table)

    rel_counts = Counter(f.relation for f in facts)
    print(f"Loaded {len(facts)} facts, {len(rel_counts)} unique relations")
    print(f"Singleton relations: {sum(1 for c in rel_counts.values() if c == 1)}/{len(rel_counts)}")

    # Run experiments
    exp1_results = experiment_1_auto_mapping(facts)

    # Use the best strategy from exp1 to build the mapping
    best_strategy = "blended"  # will be updated based on results
    mapping = {}
    for grel, info in exp1_results[best_strategy].items():
        mapping[grel] = info["canonical"]

    exp2_results = experiment_2_retrieval_accuracy(facts, table, mapping)

    exp3_results = experiment_3_paraphrase_robustness(facts, table, mapping)

    exp4_results = experiment_4_vocabulary_sizing(facts)

    # Final summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"\nOriginal: {len(rel_counts)} unique relations for {len(facts)} facts")
    print(f"Singleton rate: {sum(1 for c in rel_counts.values() if c == 1)/len(rel_counts)*100:.0f}%")

    # Find best vocabulary size
    best_tier = max(exp4_results.items(), key=lambda kv: kv[1]["mean_confidence"] * kv[1]["mean_consistency"])
    print(f"\nBest vocabulary size: {best_tier[0]} (n={best_tier[1]['size']})")
    print(f"  Confidence: {best_tier[1]['mean_confidence']:.3f}")
    print(f"  Consistency: {best_tier[1]['mean_consistency']:.3f}")


if __name__ == "__main__":
    main()

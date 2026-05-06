"""S1 Superscale: Multi-domain synthetic fact corpus generator.

Generates typed (subject, relation, object) triples across multiple domains
with realistic entity names, typed relations, and configurable scale.
Designed to stress-test Nexus-20's HRR pipeline at scale.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Triple:
    subject: str
    subject_type: str
    relation: str
    object_: str
    object_type: str


DOMAIN_SPECS = {
    "geography": {
        "subject_types": ["country", "city", "river", "mountain", "ocean", "region", "island", "lake"],
        "object_types": ["country", "city", "continent", "language", "currency", "climate_zone", "integer", "year"],
        "relations": {
            ("country", "city"): ["capital", "largest_city", "second_largest_city"],
            ("country", "continent"): ["located_in"],
            ("country", "language"): ["official_language", "widely_spoken_language"],
            ("country", "currency"): ["uses_currency"],
            ("country", "climate_zone"): ["climate"],
            ("country", "country"): ["borders", "allied_with"],
            ("city", "country"): ["located_in", "capital_of"],
            ("city", "river"): ["on_river"],
            ("city", "climate_zone"): ["climate"],
            ("river", "ocean"): ["flows_into"],
            ("river", "country"): ["runs_through"],
            ("mountain", "country"): ["located_in"],
            ("mountain", "continent"): ["on_continent"],
            ("region", "country"): ["part_of"],
            ("island", "ocean"): ["in_ocean"],
            ("island", "country"): ["belongs_to"],
            ("lake", "country"): ["located_in"],
        },
        "entity_templates": {
            "country": ["{}, Republic of", "Kingdom of {}", "Federal Republic of {}", "{}", "United {} of {}", "Commonwealth of {}"],
            "city": ["{} City", "New {}", "Old {}", "{}town", "{}burg", "{}port", "{}ville"],
            "river": ["River {}", "{} Creek", "{} Brook", "Great {} River"],
            "mountain": ["Mount {}", "Peak {}", "{} Ridge", "{} Summit"],
            "ocean": ["{} Ocean", "{} Sea"],
            "continent": ["{}", "Greater {}", "Lesser {}"],
            "region": ["{} Region", "{} Province", "{} District", "{} Territory"],
            "island": ["{} Isle", "{} Island", "Isle of {}"],
            "lake": ["Lake {}", "{} Lake", "Great {} Lake"],
            "language": ["{}", "{}ish", "{}ian", "Old {}", "Modern {}"],
            "currency": ["{} Dollar", "{} Franc", "{} Pound", "{} Euro", "{} Mark", "{} Krone"],
            "climate_zone": ["Tropical", "Arid", "Temperate_{}", "Continental_{}", "Polar", "Mediterranean_{}"],
            "integer": ["{}", "{}0", "{}00", "{}000"],
            "year": ["1{}0", "1{}1", "1{}5", "1{}9", "2{}0"],
        },
    },
    "biography": {
        "subject_types": ["person", "scientist", "politician", "artist", "athlete"],
        "object_types": ["country", "city", "university", "company", "field", "year", "integer"],
        "relations": {
            ("person", "country"): ["born_in", "died_in", "citizen_of", "lived_in"],
            ("person", "city"): ["born_in", "died_in", "worked_in", "raised_in"],
            ("person", "university"): ["educated_at", "professor_at", "alumni_of"],
            ("person", "company"): ["founded", "ceo_of", "worked_at", "board_member_of"],
            ("person", "field"): ["known_for", "pioneer_of", "contributor_to"],
            ("person", "year"): ["born_in", "died_in"],
            ("person", "integer"): ["age_at_death", "number_of_children", "number_of_publications"],
            ("scientist", "field"): ["research_area", "discovered"],
            ("politician", "country"): ["governed", "represented"],
            ("artist", "field"): ["known_for", "pioneer_of"],
            ("athlete", "country"): ["represented", "born_in"],
            ("athlete", "integer"): ["career_goals", "medals_won"],
        },
        "entity_templates": {
            "person": ["Dr. {}", "Prof. {}", "{}", "Sir {}", "{} Jr.", "{} Sr."],
            "scientist": ["Dr. {}", "Prof. {}", "{}"],
            "politician": ["Sen. {}", "Gov. {}", "Pres. {}", "{}"],
            "artist": ["{}", "{} the Elder", "{} the Younger"],
            "athlete": ["{}", "Captain {}", "{}"],
            "country": ["{}", "Republic of {}", "Kingdom of {}"],
            "city": ["{} City", "New {}", "{}town"],
            "university": ["University of {}", "{} Institute", "{} College", "{} State University"],
            "company": ["{} Corp", "{} Inc", "{} Industries", "{} Technologies", "The {} Group"],
            "field": ["{}", "{} Studies", "Applied {}", "Advanced {}", "{} Engineering"],
            "year": ["1{}0", "1{}5", "1{}8", "19{}0", "19{}5", "20{}0"],
            "integer": ["{}", "{}0", "{}00"],
        },
    },
    "science": {
        "subject_types": ["element", "compound", "planet", "disease", "organism", "theory"],
        "object_types": ["element", "compound", "planet", "field", "year", "integer", "scientist"],
        "relations": {
            ("element", "integer"): ["atomic_number", "atomic_mass", "density", "melting_point"],
            ("element", "field"): ["discovered_in_field"],
            ("element", "year"): ["discovered_in"],
            ("element", "scientist"): ["discovered_by"],
            ("compound", "element"): ["contains_element"],
            ("compound", "field"): ["used_in"],
            ("planet", "integer"): ["distance_from_sun", "number_of_moons", "orbital_period"],
            ("planet", "year"): ["discovered_in"],
            ("disease", "field"): ["treated_in", "studied_in"],
            ("disease", "organism"): ["caused_by", "affects"],
            ("organism", "field"): ["studied_in"],
            ("organism", "integer"): ["chromosome_count", "average_lifespan"],
            ("theory", "scientist"): ["proposed_by"],
            ("theory", "year"): ["proposed_in"],
            ("theory", "field"): ["belongs_to"],
        },
        "entity_templates": {
            "element": ["{}", "{}ium", "{}on", "{}gen", "{}ine"],
            "compound": ["{} oxide", "{} chloride", "{} sulfate", "{} acid", "di{}"],
            "planet": ["{}", "Proxima {}", "{} Prime", "Kepler-{}b"],
            "disease": ["{} syndrome", "{} disease", "{} disorder", "chronic {}"],
            "organism": ["{}", "{} bacterium", "{} virus", "{} fungus", "{} organism"],
            "theory": ["{} theory", "{} principle", "{} law", "{} hypothesis", "{} framework"],
            "field": ["{}", "{} Studies", "Applied {}", "Theoretical {}", "{} Engineering"],
            "year": ["1{}0", "1{}5", "18{}0", "19{}0", "19{}5", "20{}0"],
            "integer": ["{}", "{}0", "{}00", "{}000"],
            "scientist": ["Dr. {}", "Prof. {}", "{}"],
        },
    },
    "organizations": {
        "subject_types": ["company", "ngo", "government_agency", "university", "sports_team"],
        "object_types": ["country", "city", "company", "year", "integer", "field"],
        "relations": {
            ("company", "country"): ["headquartered_in", "operates_in", "founded_in_country"],
            ("company", "city"): ["headquartered_in", "office_in"],
            ("company", "year"): ["founded_in", "went_public_in", "acquired_in"],
            ("company", "integer"): ["revenue_billions", "employee_count", "market_cap_billions"],
            ("company", "field"): ["industry", "sector"],
            ("company", "company"): ["subsidiary_of", "competes_with", "acquired"],
            ("ngo", "country"): ["operates_in", "headquartered_in"],
            ("ngo", "field"): ["focus_area"],
            ("ngo", "year"): ["founded_in"],
            ("government_agency", "country"): ["belongs_to"],
            ("government_agency", "field"): ["oversees"],
            ("university", "city"): ["located_in"],
            ("university", "country"): ["located_in"],
            ("university", "year"): ["founded_in"],
            ("university", "integer"): ["student_count", "faculty_count"],
            ("sports_team", "city"): ["based_in"],
            ("sports_team", "year"): ["founded_in"],
            ("sports_team", "integer"): ["championships_won"],
        },
        "entity_templates": {
            "company": ["{} Corp", "{} Inc", "{} Industries", "{} Technologies", "{} Group", "{} Ltd"],
            "ngo": ["{} Foundation", "{} Initiative", "{} Alliance", "International {} Fund"],
            "government_agency": ["{} Department", "{} Agency", "{} Bureau", "{} Commission"],
            "university": ["University of {}", "{} State University", "{} Institute", "{} College"],
            "sports_team": ["{} FC", "{} United", "{} City", "{} Athletic", "The {} Lions"],
            "country": ["{}", "Republic of {}", "Kingdom of {}"],
            "city": ["{} City", "New {}", "{}town"],
            "year": ["1{}0", "18{}5", "19{}0", "19{}5", "20{}0"],
            "integer": ["{}", "{}0", "{}00", "{}000"],
            "field": ["{}", "{} Studies", "Applied {}", "{} Engineering"],
        },
    },
    "history": {
        "subject_types": ["event", "war", "treaty", "dynasty", "civilization"],
        "object_types": ["country", "year", "person", "city", "event", "dynasty"],
        "relations": {
            ("event", "year"): ["occurred_in", "started_in", "ended_in"],
            ("event", "country"): ["involved", "location"],
            ("event", "person"): ["led_by", "initiated_by"],
            ("event", "city"): ["took_place_in"],
            ("war", "country"): ["fought_between", "victor"],
            ("war", "year"): ["started_in", "ended_in"],
            ("war", "person"): ["led_by"],
            ("treaty", "year"): ["signed_in"],
            ("treaty", "country"): ["signed_by"],
            ("treaty", "city"): ["signed_in"],
            ("dynasty", "country"): ["ruled"],
            ("dynasty", "year"): ["started_in", "ended_in"],
            ("dynasty", "person"): ["founded_by"],
            ("civilization", "region", ): ["located_in"],
            ("civilization", "year"): ["emerged_in", "collapsed_in"],
        },
        "entity_templates": {
            "event": ["{} Rebellion", "{} Revolution", "The {} Crisis", "{} Uprising", "{} Massacre"],
            "war": ["{} War", "War of {}", "Great {} Conflict", "{} Campaign"],
            "treaty": ["Treaty of {}", "{} Accords", "{} Convention", "{} Pact", "{} Agreement"],
            "dynasty": ["{} Dynasty", "{} Empire", "{} Kingdom", "House of {}"],
            "civilization": ["{} Civilization", "{} Culture", "{} Empire", "Ancient {}"],
            "country": ["{}", "Republic of {}", "Kingdom of {}"],
            "city": ["{} City", "New {}", "{}town"],
            "year": ["-{}0", "{} BC", "1{}0", "1{}5", "19{}0", "20{}0"],
            "person": ["{}", "King {}", "Emperor {}", "General {}", "Admiral {}"],
            "region": ["{} Region", "{} Peninsula", "{} Valley"],
        },
    },
}


def _generate_entity_name(etype: str, templates: dict[str, list[str]], stem: str) -> str:
    options = templates.get(etype, ["{}"])
    template = random.choice(options)
    n_slots = template.count("{}")
    return template.format(*([stem] * n_slots)).strip()


def _generate_stem(rng: random.Random, length: int = 1) -> str:
    consonants = "bcdfghjklmnpqrstvwxyz"
    vowels = "aeiou"
    parts = []
    for _ in range(length):
        parts.append(rng.choice(consonants).upper() + rng.choice(vowels) + rng.choice(consonants))
    return "".join(parts)


def generate_corpus(
    n_facts: int = 10000,
    n_domains: int = 5,
    seed: int = 42,
) -> list[Triple]:
    rng = random.Random(seed)
    domains = list(DOMAIN_SPECS.keys())[:n_domains]
    facts_per_domain = n_facts // n_domains
    remaining = n_facts - facts_per_domain * n_domains

    all_triples: list[Triple] = []
    entity_registry: dict[str, dict[tuple[str, str], str]] = {}

    for domain_idx, domain_name in enumerate(domains):
        spec = DOMAIN_SPECS[domain_name]
        domain_facts = facts_per_domain + (1 if domain_idx < remaining else 0)
        local_entities: dict[tuple[str, str], str] = {}

        templates = spec["entity_templates"]
        relations = spec["relations"]

        entity_counter: dict[str, int] = {}

        def get_or_create(etype: str) -> str:
            key = (domain_name, etype)
            if key in local_entities:
                return local_entities[key]
            entity_counter[etype] = entity_counter.get(etype, 0) + 1
            stem = _generate_stem(rng, rng.randint(2, 3))
            name = _generate_entity_name(etype, templates, stem)
            attempts = 0
            while name in {local_entities[k2] for k2 in local_entities if local_entities[k2] == name} and attempts < 50:
                stem = _generate_stem(rng, rng.randint(2, 3))
                name = _generate_entity_name(etype, templates, stem)
                attempts += 1
            local_entities[key] = name
            return name

        def ensure_count(etype: str, min_count: int) -> list[str]:
            existing = [local_entities[(domain_name, etype, i)]
                        for i in range(entity_counter.get(etype, 0))
                        if (domain_name, etype, i) in local_entities]
            while len(existing) < min_count:
                idx = len(existing)
                stem = _generate_stem(rng, rng.randint(2, 3))
                name = _generate_entity_name(etype, templates, stem)
                key = (domain_name, etype, idx)
                local_entities[key] = name
                existing.append(name)
                entity_counter[etype] = max(entity_counter.get(etype, 0), idx + 1)
            return existing

        valid_pairs = list(relations.keys())
        if not valid_pairs:
            continue

        for _ in range(domain_facts):
            (subj_type, obj_type) = rng.choice(valid_pairs)
            rel_options = relations[(subj_type, obj_type)]
            relation = rng.choice(rel_options)

            subj_stems = ensure_count(subj_type, 20)
            obj_stems = ensure_count(obj_type, 20)

            s_idx = rng.randint(0, len(subj_stems) - 1)
            o_idx = rng.randint(0, len(obj_stems) - 1)

            subj_name = subj_stems[s_idx]
            obj_name = obj_stems[o_idx]

            t = Triple(
                subject=subj_name,
                subject_type=subj_type,
                relation=relation,
                object_=obj_name,
                object_type=obj_type,
            )
            all_triples.append(t)

    return all_triples


def triples_to_nexus_facts(triples: list[Triple]):
    """Convert Triple list to Nexus-20 compatible Fact objects + EntityTable + Schema."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from nexus20.ids import EntityId, EntityTable
    from nexus20.hrr_store import Fact
    from nexus20.schema import RelationSchema

    table = EntityTable()
    schema = RelationSchema()
    eid_map: dict[str, EntityId] = {}

    all_entities: set[str] = set()
    for t in triples:
        all_entities.add(t.subject)
        all_entities.add(t.object_)

    for name in sorted(all_entities):
        etype = None
        for t in triples:
            if t.subject == name:
                etype = t.subject_type
                break
            if t.object_ == name:
                etype = t.object_type
                break
        eid = table.add(name, type=etype)
        eid_map[name] = eid

    facts: list[Fact] = []
    for t in triples:
        subj_eid = eid_map[t.subject]
        obj_eid = eid_map[t.object_]
        facts.append(Fact(subject=subj_eid, relation=t.relation, object=obj_eid))
        schema.observe(t.subject_type, t.relation, t.object_type)

    return facts, table, schema


def save_corpus(triples: list[Triple], path: str | Path) -> None:
    data = [
        {
            "subject": t.subject,
            "subject_type": t.subject_type,
            "relation": t.relation,
            "object": t.object_,
            "object_type": t.object_type,
        }
        for t in triples
    ]
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_corpus(path: str | Path) -> list[Triple]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Triple(
            subject=d["subject"],
            subject_type=d["subject_type"],
            relation=d["relation"],
            object_=d["object"],
            object_type=d["object_type"],
        )
        for d in data
    ]


if __name__ == "__main__":
    corpus = generate_corpus(n_facts=10000, n_domains=5, seed=42)
    out = Path(__file__).parent / "corpus_10k.json"
    save_corpus(corpus, out)
    print(f"Generated {len(corpus)} triples -> {out}")
    domains = set(t.subject_type.split("_")[0] for t in corpus)
    unique_subj = len(set(t.subject for t in corpus))
    unique_obj = len(set(t.object_ for t in corpus))
    unique_rels = len(set(t.relation for t in corpus))
    print(f"  Unique subjects: {unique_subj}")
    print(f"  Unique objects: {unique_obj}")
    print(f"  Unique relations: {unique_rels}")
    print(f"  Total unique entities: {unique_subj + unique_obj}")

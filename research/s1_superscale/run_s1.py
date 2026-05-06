"""S1 Superscale: 10K Fact Ingestion Baseline Experiment.

Ingests the generated corpus through Nexus-20 pipeline and measures:
- HRR store build time and peak memory
- Per-entity recall accuracy (exact match)
- Multi-hop chain accuracy (2-hop, 3-hop)
- Disambiguation resolution accuracy
- End-to-end query latency (p50, p95, p99)
- Memory footprint (RSS)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

LAB_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if LAB_ROOT not in sys.path:
    sys.path.insert(0, LAB_ROOT)

from nexus20.encoder import TextEncoder
from nexus20.hrr_store import Fact, HRRStore
from nexus20.ids import EntityId, EntityTable
from nexus20.schema import RelationSchema

from corpus import Triple, generate_corpus, load_corpus, save_corpus, triples_to_nexus_facts


def get_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        import os
        try:
            return os.process_info()[2] / 1024.0
        except Exception:
            return 0.0


def run_s1(
    n_facts: int = 10000,
    n_domains: int = 5,
    dim: int = 2048,
    seed: int = 42,
    n_probe_samples: int = 200,
    n_latency_samples: int = 500,
) -> dict[str, Any]:
    print(f"=== S1 Superscale Baseline: n_facts={n_facts}, dim={dim}, seed={seed} ===")

    # --- Phase 1: Generate corpus ---
    corpus_path = Path(__file__).parent / f"corpus_{n_facts}.json"
    if corpus_path.exists():
        triples = load_corpus(corpus_path)
        print(f"  Loaded existing corpus: {len(triples)} triples")
    else:
        triples = generate_corpus(n_facts=n_facts, n_domains=n_domains, seed=seed)
        save_corpus(triples, corpus_path)
        print(f"  Generated corpus: {len(triples)} triples")

    # --- Phase 2: Convert to Nexus-20 Facts ---
    facts, table, schema = triples_to_nexus_facts(triples)
    n_entities = len(table)
    n_relations = len({f.relation for f in facts})
    print(f"  Entities: {n_entities}, Relations: {n_relations}")

    # --- Phase 3: Build HRR Store ---
    rss_before = get_rss_mb()
    t0 = time.perf_counter()
    encoder = TextEncoder(output_dim=dim, seed=seed)
    store = HRRStore(encoder=encoder, dim=dim, seed=seed)
    store.build(facts)
    build_time = time.perf_counter() - t0
    rss_after = get_rss_mb()
    mem_delta = max(rss_after - rss_before, rss_after)

    print(f"  Build time: {build_time:.2f}s, Memory delta: {mem_delta:.1f} MB")
    print(f"  Store targets: {len(store.targets)}, subject_memory entries: {len(store.subject_memory)}")

    # --- Phase 4: Per-entity Recall Accuracy ---
    # Sample entities and probe all their stored facts
    all_entities = table.all_eids()
    if len(all_entities) > n_probe_samples:
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(len(all_entities), size=n_probe_samples, replace=False)
        sample_entities = [all_entities[i] for i in sample_idx]
    else:
        sample_entities = all_entities

    total_probes = 0
    correct_probes = 0
    per_entity_results: list[dict] = []

    for eid in sample_entities:
        label = table.label(eid)
        # Find all facts for this entity
        entity_facts = [(f.relation, _obj_key(f.object)) for f in facts if _obj_key(f.subject) == eid.eid]

        if not entity_facts:
            continue

        entity_correct = 0
        entity_total = 0
        for rel, obj_key in entity_facts:
            store.begin_query()
            results = store.set_valued_probe(eid, rel)
            store.end_query()
            entity_total += 1
            total_probes += 1
            if any(r[0] == obj_key for r in results):
                correct_probes += 1
                entity_correct += 1

        if entity_total > 0:
            per_entity_results.append({
                "entity": label,
                "correct": entity_correct,
                "total": entity_total,
                "accuracy": entity_correct / entity_total,
            })

    recall_em = correct_probes / max(total_probes, 1)

    # Also test recall purely via fact_index (should be 100%)
    fi_correct = 0
    fi_total = 0
    for eid in sample_entities:
        entity_facts = [(f.relation, _obj_key(f.object)) for f in facts if _obj_key(f.subject) == eid.eid]
        for rel, obj_key in entity_facts:
            fi_total += 1
            indexed = store.fact_index.get((eid.eid, rel), [])
            if obj_key in indexed:
                fi_correct += 1
    fact_index_em = fi_correct / max(fi_total, 1)

    # --- Phase 5: Algebraic recall (bypass fact_index) ---
    # Force algebraic unbind by checking if unbind recovers correct object
    alg_correct = 0
    alg_total = 0
    for eid in sample_entities:
        entity_facts = [(f.relation, _obj_key(f.object)) for f in facts if _obj_key(f.subject) == eid.eid]
        for rel, obj_key in entity_facts:
            alg_total += 1
            # Direct unbind
            subject_mem = store.subject_memory.get(eid.eid)
            if subject_mem is None or rel not in store._symbols:
                continue
            from nexus20.hrr_store import unbind
            decoded = unbind(subject_mem, store.symbol(rel))
            scores = np.zeros(len(store.targets))
            for i, t in enumerate(store.targets):
                if t in store._symbols:
                    scores[i] = float(decoded @ store._symbols[t])
            top_idx = int(np.argmax(scores))
            if store.targets[top_idx] == obj_key:
                alg_correct += 1
    alg_em = alg_correct / max(alg_total, 1)

    print(f"\n  === Recall Results ===")
    print(f"  Fact-index EM: {fact_index_em:.4f} ({fi_correct}/{fi_total})")
    print(f"  Set-valued probe EM: {recall_em:.4f} ({correct_probes}/{total_probes})")
    print(f"  Algebraic unbind EM: {alg_em:.4f} ({alg_correct}/{alg_total})")

    # --- Phase 6: Multi-hop Chain Accuracy ---
    # Find 2-hop and 3-hop chains in the fact graph
    chains_2hop = []
    chains_3hop = []

    # Build adjacency: subject_eid -> [(relation, object_eid)]
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for f in facts:
        adj[_obj_key(f.subject)].append((f.relation, _obj_key(f.object)))

    # 2-hop: A --(r1)--> B --(r2)--> C
    for f1 in facts:
        s1 = _obj_key(f1.subject)
        r1 = f1.relation
        o1 = _obj_key(f1.object)
        for f2 in facts:
            s2 = _obj_key(f2.subject)
            if s2 != o1:
                continue
            r2 = f2.relation
            o2 = _obj_key(f2.object)
            if o2 == s1:
                continue
            chains_2hop.append((s1, [r1, r2], o2))
            if len(chains_2hop) >= 500:
                break
        if len(chains_2hop) >= 500:
            break

    # 3-hop: A --(r1)--> B --(r2)--> C --(r3)--> D
    for f1 in facts:
        s1 = _obj_key(f1.subject)
        o1 = _obj_key(f1.object)
        r1 = f1.relation
        for f2 in facts:
            if _obj_key(f2.subject) != o1:
                continue
            o2 = _obj_key(f2.object)
            r2 = f2.relation
            if o2 == s1:
                continue
            for f3 in facts:
                if _obj_key(f3.subject) != o2:
                    continue
                o3 = _obj_key(f3.object)
                r3 = f3.relation
                if o3 == s1 or o3 == o1:
                    continue
                chains_3hop.append((s1, [r1, r2, r3], o3))
                if len(chains_3hop) >= 100:
                    break
            if len(chains_3hop) >= 100:
                break
        if len(chains_3hop) >= 100:
            break

    # Evaluate 2-hop chains
    hop2_correct = 0
    hop2_total = min(len(chains_2hop), 200)
    for i in range(hop2_total):
        start_eid, rels, expected_obj = chains_2hop[i]
        start = EntityId(start_eid)
        branches = store.chain_probe(start, rels)
        hit = any(br.terminal == expected_obj for br in branches if br.terminal is not None)
        if hit:
            hop2_correct += 1

    hop2_acc = hop2_correct / max(hop2_total, 1)

    # Evaluate 3-hop chains
    hop3_correct = 0
    hop3_total = min(len(chains_3hop), 50)
    for i in range(hop3_total):
        start_eid, rels, expected_obj = chains_3hop[i]
        start = EntityId(start_eid)
        branches = store.chain_probe(start, rels)
        hit = any(br.terminal == expected_obj for br in branches if br.terminal is not None)
        if hit:
            hop3_correct += 1

    hop3_acc = hop3_correct / max(hop3_total, 1)

    print(f"\n  === Multi-Hop Results ===")
    print(f"  2-hop chains found: {len(chains_2hop)}, tested: {hop2_total}, accuracy: {hop2_acc:.4f}")
    print(f"  3-hop chains found: {len(chains_3hop)}, tested: {hop3_total}, accuracy: {hop3_acc:.4f}")

    # --- Phase 7: Latency Benchmark ---
    # Generate random queries from the stored facts
    rng = np.random.default_rng(seed)
    query_facts = [facts[i] for i in rng.choice(len(facts), size=min(n_latency_samples, len(facts)), replace=False)]

    latencies = []
    for f in query_facts:
        subj = f.subject
        rel = f.relation

        t_start = time.perf_counter_ns()
        store.begin_query()
        _ = store.set_valued_probe(subj, rel)
        store.end_query()
        t_end = time.perf_counter_ns()

        latencies.append((t_end - t_start) / 1e6)  # ms

    latencies = np.array(latencies)
    lat_p50 = float(np.percentile(latencies, 50))
    lat_p95 = float(np.percentile(latencies, 95))
    lat_p99 = float(np.percentile(latencies, 99))
    lat_mean = float(np.mean(latencies))

    print(f"\n  === Latency Results ===")
    print(f"  Queries: {len(query_facts)}")
    print(f"  p50: {lat_p50:.2f} ms, p95: {lat_p95:.2f} ms, p99: {lat_p99:.2f} ms")
    print(f"  Mean: {lat_mean:.2f} ms")

    # --- Phase 8: Disambiguation Accuracy ---
    # Test how well entity resolution works
    from nexus20.disambiguator import Disambiguator
    disambig = Disambiguator(table, encoder=encoder)

    disambig_correct = 0
    disambig_total = 0
    for f in query_facts[:100]:
        label = table.label(f.subject)
        result = disambig.resolve(label)
        disambig_total += 1
        if result.candidates and result.candidates[0][0] == f.subject:
            disambig_correct += 1

    disambig_acc = disambig_correct / max(disambig_total, 1)

    print(f"\n  === Disambiguation Results ===")
    print(f"  Accuracy: {disambig_acc:.4f} ({disambig_correct}/{disambig_total})")

    # --- Compile results ---
    results = {
        "experiment": "s1-corpus-10k",
        "config": {
            "n_facts": n_facts,
            "n_domains": n_domains,
            "dim": dim,
            "seed": seed,
            "n_entities": n_entities,
            "n_relations": n_relations,
        },
        "metrics": {
            "build_time_s": round(build_time, 3),
            "memory_mb": round(mem_delta, 1),
            "fact_index_em": round(fact_index_em, 4),
            "set_valued_probe_em": round(recall_em, 4),
            "algebraic_unbind_em": round(alg_em, 4),
            "hop2_accuracy": round(hop2_acc, 4),
            "hop2_total": hop2_total,
            "hop3_accuracy": round(hop3_acc, 4),
            "hop3_total": hop3_total,
            "latency_p50_ms": round(lat_p50, 2),
            "latency_p95_ms": round(lat_p95, 2),
            "latency_p99_ms": round(lat_p99, 2),
            "latency_mean_ms": round(lat_mean, 2),
            "disambiguation_accuracy": round(disambig_acc, 4),
            "total_probes": total_probes,
            "correct_probes": correct_probes,
        },
    }

    # Save
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"s1_10k_dim{dim}_seed{seed}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Results saved to {out_path}")

    # Verdict
    print(f"\n=== VERDICT ===")
    verdict = "SUCCESS"
    reasons = []
    if recall_em < 0.95:
        verdict = "PARTIAL"
        reasons.append(f"recall_em={recall_em:.4f} < 0.95")
    if lat_p95 > 100:
        verdict = "PARTIAL" if verdict != "PARTIAL" else verdict
        reasons.append(f"lat_p95={lat_p95:.2f}ms > 100ms")
    if hop2_acc < 0.90:
        verdict = "PARTIAL"
        reasons.append(f"hop2_acc={hop2_acc:.4f} < 0.90")
    if not reasons:
        reasons.append("All criteria met")

    print(f"  Verdict: {verdict}")
    for r in reasons:
        print(f"  - {r}")

    return results


def _obj_key(value: EntityId | str) -> str:
    return value.eid if isinstance(value, EntityId) else str(value)


if __name__ == "__main__":
    result = run_s1(n_facts=10000, n_domains=5, dim=2048, seed=42)

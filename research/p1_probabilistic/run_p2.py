"""P2 Probabilistic Language: Can HRR probability distributions generalize and generate novel outputs?

D-2849 showed HRR weighted superposition is a probability-distribution memory:
- Top-1 = 99.3% at n=100, d=4096
- Spearman = 0.861 — HRR knows the *relative* probabilities, not just the top token
- Frequency ordering emerges naturally from weighted superposition

This experiment tests the REAL implication: does the HRR probability space have
geometric structure that enables:

1. GENERALIZATION: If we store (context_A → [token_1: 0.5, token_2: 0.3, token_3: 0.2])
   and context_B is *similar* to context_A (nearby in vector space), does probing
   context_B yield a *smoothed* probability distribution that blends nearby stored
   distributions? Can HRR predict for contexts it has NEVER seen?

2. COMPOSITION: If we store that "cats chase mice" (chase|cats → mice: high prob)
   and "dogs chase cats" (chase|dogs → cats: high prob), can HRR compose these
   to predict "dogs chase mice" without ever storing it? This tests whether
   bind/unbind algebra composes probability distributions.

3. NOVEL OUTPUT: Can combining multiple stored distributions yield valid predictions
   that were never explicitly stored? E.g., if we store bigram stats from text,
   can HRR produce plausible continuations for novel word sequences?

4. SCALING: How does generalization quality scale with n_contexts and vocab?
   At what point does the probability space lose its structure?
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)).real.astype(np.float32)


def unbind(bound: np.ndarray, key: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.fft(bound) * np.conj(np.fft.fft(key))).real.astype(np.float32)


def symbol(rng: np.random.Generator, dim: int) -> np.ndarray:
    vec = rng.standard_normal(dim).astype(np.float32)
    spectrum = np.fft.fft(vec)
    phases = spectrum / np.maximum(np.abs(spectrum), 1e-12)
    unitary = np.fft.ifft(phases).real.astype(np.float32)
    norm = np.linalg.norm(unitary)
    return unitary / norm if norm > 0 else unitary


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / max(n, 1e-12))


# =========================================================================
# Experiment 1: GENERALIZATION — Smooth interpolation in probability space
# =========================================================================

def exp1_generalization(
    dim: int = 4096,
    n_stored: int = 50,
    n_test: int = 50,
    n_continuations: int = 4,
    vocab_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Store n_stored context→probability distributions. Create n_test NEW contexts
    that are linear blends of 2 stored contexts. Test whether probing the blended
    context yields a probability distribution that smoothly interpolates between
    the two stored distributions."""
    rng = np.random.default_rng(seed)

    token_vecs = np.vstack([symbol(rng, dim) for _ in range(vocab_size)])
    context_vecs = np.vstack([symbol(rng, dim) for _ in range(n_stored)])

    # Each stored context maps to n_continuations tokens with Zipf weights
    memory = np.zeros(dim, dtype=np.float32)
    stored_dists: list[list[tuple[int, float]]] = []

    for c_idx in range(n_stored):
        token_indices = rng.choice(vocab_size, size=n_continuations, replace=False)
        weights = np.ones(n_continuations, dtype=np.float32)
        weights /= np.arange(1, n_continuations + 1)
        weights /= weights.sum()

        assignments = [(int(t), float(w)) for t, w in zip(token_indices, weights)]
        stored_dists.append(assignments)

        for token_idx, weight in zip(token_indices, weights):
            binding = bind(context_vecs[c_idx], token_vecs[token_idx])
            memory += weight * binding

    # For each test: blend two stored contexts with weight alpha
    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    results_by_alpha: dict[float, dict] = {}

    for alpha in alphas:
        spearman_values = []
        kl_values = []
        l1_values = []

        for _ in range(n_test):
            # Pick two random stored contexts
            i, j = rng.choice(n_stored, size=2, replace=False)

            # Create blended context vector
            blended_vec = alpha * context_vecs[i] + (1 - alpha) * context_vecs[j]
            blended_vec /= np.linalg.norm(blended_vec)  # re-normalize

            # Ground truth: blended distribution (alpha * dist_i + (1-alpha) * dist_j)
            gt_dist = np.zeros(vocab_size, dtype=np.float32)
            for tok, w in stored_dists[i]:
                gt_dist[tok] += alpha * w
            for tok, w in stored_dists[j]:
                gt_dist[tok] += (1 - alpha) * w

            # Probe HRR with blended context
            decoded = unbind(memory, blended_vec)
            hrr_scores = token_vecs @ decoded

            # Compare HRR output distribution to ground truth blend
            # Only compare over tokens that appear in either stored distribution
            relevant_tokens = set()
            for tok, _ in stored_dists[i]:
                relevant_tokens.add(tok)
            for tok, _ in stored_dists[j]:
                relevant_tokens.add(tok)
            relevant_tokens = sorted(relevant_tokens)

            gt_vals = np.array([gt_dist[t] for t in relevant_tokens])
            hrr_vals = np.array([hrr_scores[t] for t in relevant_tokens])

            # Normalize both to probability distributions
            gt_probs = gt_vals / max(gt_vals.sum(), 1e-12)
            hrr_probs = np.maximum(hrr_vals, 0)
            hrr_probs = hrr_probs / max(hrr_probs.sum(), 1e-12)

            # Spearman rank correlation
            if len(gt_probs) >= 2 and gt_probs.std() > 1e-12 and hrr_probs.std() > 1e-12:
                sp, _ = stats.spearmanr(gt_probs, hrr_probs)
                if not np.isnan(sp):
                    spearman_values.append(float(sp))

            # L1 distance (total variation)
            l1 = float(np.abs(gt_probs - hrr_probs).sum())
            l1_values.append(l1)

            # KL divergence (with epsilon to avoid log(0))
            eps = 1e-10
            kl = float(np.sum(gt_probs * np.log((gt_probs + eps) / (hrr_probs + eps))))
            kl_values.append(kl)

        results_by_alpha[alpha] = {
            "spearman_mean": round(float(np.mean(spearman_values)), 4) if spearman_values else 0,
            "spearman_std": round(float(np.std(spearman_values)), 4) if spearman_values else 0,
            "l1_mean": round(float(np.mean(l1_values)), 4),
            "kl_mean": round(float(np.mean(kl_values)), 4),
            "n_tests": n_test,
        }

    return {
        "experiment": "exp1_generalization",
        "dim": dim,
        "n_stored": n_stored,
        "vocab_size": vocab_size,
        "results_by_alpha": results_by_alpha,
    }


# =========================================================================
# Experiment 2: COMPOSITION — Algebraic chaining of probability distributions
# =========================================================================

def exp2_composition(
    dim: int = 4096,
    n_entities: int = 50,
    n_relations: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Store entity-relation-entity triples as weighted HRR bindings.
    Test whether 2-hop algebraic chaining (unbind A's memory with rel1,
    then unbind result with rel2) produces probability distributions
    that predict the 2-hop target — even when the 2-hop path was
    NEVER stored as a direct association."""
    rng = np.random.default_rng(seed)

    entity_vecs = np.vstack([symbol(rng, dim) for _ in range(n_entities)])
    relation_vecs = np.vstack([symbol(rng, dim) for _ in range(n_relations)])

    # Build a fact graph: random (subject, relation, object) triples
    # Ensure there are 2-hop chains: A --r1--> B --r2--> C
    n_facts_per_rel = 5
    facts: list[tuple[int, int, int]] = []

    for r_idx in range(n_relations):
        for _ in range(n_facts_per_rel):
            s = int(rng.integers(0, n_entities))
            o = int(rng.integers(0, n_entities))
            while o == s:
                o = int(rng.integers(0, n_entities))
            facts.append((s, r_idx, o))

    # Build per-subject HRR memories
    subject_memories: dict[int, np.ndarray] = {}
    for s in range(n_entities):
        subject_memories[s] = np.zeros(dim, dtype=np.float32)

    for s, r, o in facts:
        binding = bind(relation_vecs[r], entity_vecs[o])
        subject_memories[s] += binding

    # Find 2-hop chains: A --r1--> B --r2--> C
    # where A ≠ C (no trivial cycles)
    chains = []
    adj: dict[tuple[int, int], list[int]] = {}
    for s, r, o in facts:
        adj.setdefault((s, r), []).append(o)

    for s1, r1, o1 in facts:
        for s2, r2, o2 in facts:
            if s2 != o1 or r2 == r1:
                continue
            if o2 == s1:
                continue
            chains.append((s1, r1, o1, r2, o2))
            if len(chains) >= 500:
                break
        if len(chains) >= 500:
            break

    # Evaluate 2-hop composition
    # Method: unbind A's memory with r1 to get candidate for B,
    # then take top candidate's memory and unbind with r2 to get prediction for C
    top1_correct = 0
    top3_correct = 0
    top5_correct = 0
    total = min(len(chains), 200)

    prob_correct_spearman_values = []

    for i in range(total):
        s1, r1, o1_actual, r2, o2_actual = chains[i]

        # Hop 1: unbind A's memory with r1
        hop1_decoded = unbind(subject_memories[s1], relation_vecs[r1])
        hop1_scores = entity_vecs @ hop1_decoded
        hop1_ranked = np.argsort(hop1_scores)[::-1]

        # Check if actual o1 is in top candidates
        o1_found = False
        for k in range(min(5, len(hop1_ranked))):
            if hop1_ranked[k] == o1_actual:
                o1_found = True
                break

        # Hop 2: take the TOP predicted intermediate entity and unbind its memory with r2
        hop1_top = int(hop1_ranked[0])
        hop2_decoded = unbind(subject_memories[hop1_top], relation_vecs[r2])
        hop2_scores = entity_vecs @ hop2_decoded
        hop2_ranked = np.argsort(hop2_scores)[::-1]

        if hop2_ranked[0] == o2_actual:
            top1_correct += 1
        if o2_actual in hop2_ranked[:3]:
            top3_correct += 1
        if o2_actual in hop2_ranked[:5]:
            top5_correct += 1

        # Also test: probability distribution at hop 2
        # Does the HRR probability distribution over entities at hop 2
        # rank o2_actual higher than random? (Spearman of full dist)
        hop2_probs = np.maximum(hop2_scores, 0)
        hop2_probs /= max(hop2_probs.sum(), 1e-12)
        gt = np.zeros(n_entities, dtype=np.float32)
        gt[o2_actual] = 1.0
        if hop2_probs.std() > 1e-12:
            sp, _ = stats.spearmanr(gt, hop2_probs)
            if not np.isnan(sp):
                prob_correct_spearman_values.append(float(sp))

    # Also test: direct unbind (no intermediate snap) — pure algebraic 2-hop
    # bind(r1, bind(r2, entity)) stored; unbind twice should recover
    direct2_memory = np.zeros(dim, dtype=np.float32)
    for s, r, o in facts:
        double_binding = bind(relation_vecs[r], entity_vecs[o])
        subject_memories_direct = subject_memories[s]  # already has single bindings

    # Direct 2-hop: unbind subject memory with r1 to get (r2, o2) superposition,
    # then unbind that with r2 to get o2 directly
    # This tests whether nested unbind preserves probability structure
    direct_top1 = 0
    direct_top3 = 0
    direct_total = min(len(chains), 200)

    for i in range(direct_total):
        s1, r1, o1_actual, r2, o2_actual = chains[i]

        # Compose: unbind(s1_memory, r1) gives mix of (r_x, o_x) bindings
        # We want: unbind(unbind(s1_memory, r1), r2) — but this only works
        # if s1 directly stores bind(r1, bind(r2, o2)). It doesn't —
        # s1 stores bind(r1, o1), and o1 stores bind(r2, o2).
        # So we need: unbind(unbind(s1_memory, r1)_decoded_as_entity_memory, r2)
        # This is the same as above. The key question is whether the probability
        # DISTRIBUTION at hop 2 is meaningful even when exact retrieval fails.
        pass  # Already measured above

    return {
        "experiment": "exp2_composition",
        "dim": dim,
        "n_entities": n_entities,
        "n_relations": n_relations,
        "n_chains_tested": total,
        "top1_accuracy": round(top1_correct / max(total, 1), 4),
        "top3_accuracy": round(top3_correct / max(total, 1), 4),
        "top5_accuracy": round(top5_correct / max(total, 1), 4),
        "spearman_mean": round(float(np.mean(prob_correct_spearman_values)), 4) if prob_correct_spearman_values else 0,
    }


# =========================================================================
# Experiment 3: NOVEL OUTPUT — Generating unseen continuations
# =========================================================================

def exp3_novel_output(
    dim: int = 4096,
    n_contexts: int = 100,
    vocab_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Store bigram statistics. Then test whether composing TWO stored contexts
    via algebraic operations produces a VALID probability distribution for a
    NOVEL context that was never stored.

    Specifically: if we have stored:
      - context_A → {t1: 0.5, t2: 0.3, t3: 0.2}
      - context_B → {t4: 0.4, t2: 0.35, t5: 0.25}

    Can we construct a NOVEL context_C = bind(context_A, context_B) and probe
    it to get a meaningful probability distribution? If so, what does it look like?

    Also test: unbind(memory, bind(context_A, context_B)) — composing context queries.
    And: bind(context_A, some_role) + bind(context_B, some_role) — adding distributions.
    """
    rng = np.random.default_rng(seed)

    token_vecs = np.vstack([symbol(rng, dim) for _ in range(vocab_size)])
    context_vecs = np.vstack([symbol(rng, dim) for _ in range(n_contexts)])

    # Build memory with weighted associations
    memory = np.zeros(dim, dtype=np.float32)
    stored_dists: list[list[tuple[int, float]]] = []

    for c_idx in range(n_contexts):
        n_cont = rng.integers(2, 6)
        token_indices = rng.choice(vocab_size, size=n_cont, replace=False)
        weights = np.ones(n_cont, dtype=np.float32)
        weights /= np.arange(1, n_cont + 1)
        weights /= weights.sum()

        assignments = [(int(t), float(w)) for t, w in zip(token_indices, weights)]
        stored_dists.append(assignments)

        for token_idx, weight in zip(token_indices, weights):
            binding = bind(context_vecs[c_idx], token_vecs[token_idx])
            memory += weight * binding

    # --- Test A: Composed context query = bind(ctx_A, ctx_B) ---
    # Theory: if we query with a compound context, does HRR return
    # something meaningful? It should return the intersection/union
    # of the two distributions, weighted by how the compound key
    # interacts with the stored bindings.
    n_composition_tests = 100
    sp_composed = []
    sp_addition = []
    l1_composed = []
    l1_addition = []

    for _ in range(n_composition_tests):
        i, j = rng.choice(n_contexts, size=2, replace=False)

        # Method 1: Composed query — unbind(memory, bind(ctx_i, ctx_j))
        composed_key = bind(context_vecs[i], context_vecs[j])
        decoded_composed = unbind(memory, composed_key)
        scores_composed = token_vecs @ decoded_composed

        # Method 2: Addition of distributions — unbind(memory, ctx_i) + unbind(memory, ctx_j)
        decoded_i = unbind(memory, context_vecs[i])
        decoded_j = unbind(memory, context_vecs[j])
        scores_addition = token_vecs @ (decoded_i + decoded_j)

        # Ground truth: union of both distributions, renormalized
        gt_union = np.zeros(vocab_size, dtype=np.float32)
        for tok, w in stored_dists[i]:
            gt_union[tok] += w * 0.5
        for tok, w in stored_dists[j]:
            gt_union[tok] += w * 0.5
        gt_union /= max(gt_union.sum(), 1e-12)

        # Only evaluate over tokens that appear in either distribution
        relevant = sorted(set(t for t, _ in stored_dists[i]) | set(t for t, _ in stored_dists[j]))

        gt_rel = np.array([gt_union[t] for t in relevant])

        # Composed method
        comp_rel = np.maximum(np.array([scores_composed[t] for t in relevant]), 0)
        comp_rel /= max(comp_rel.sum(), 1e-12)

        # Addition method
        add_rel = np.maximum(np.array([scores_addition[t] for t in relevant]), 0)
        add_rel /= max(add_rel.sum(), 1e-12)

        if gt_rel.std() > 1e-12 and comp_rel.std() > 1e-12:
            sp, _ = stats.spearmanr(gt_rel, comp_rel)
            if not np.isnan(sp):
                sp_composed.append(float(sp))

        if gt_rel.std() > 1e-12 and add_rel.std() > 1e-12:
            sp, _ = stats.spearmanr(gt_rel, add_rel)
            if not np.isnan(sp):
                sp_addition.append(float(sp))

        l1_composed.append(float(np.abs(gt_rel - comp_rel).sum()))
        l1_addition.append(float(np.abs(gt_rel - add_rel).sum()))

    # --- Test B: Does HRR generalize to UNSEEN contexts? ---
    # Create completely new context vectors (never stored) and see
    # if probing them yields ANY coherent distribution (above random baseline)
    n_unseen = 50
    sp_unseen_vs_nearest = []
    novelty_ratio = []

    for _ in range(n_unseen):
        # Create a novel context
        novel_vec = symbol(rng, dim)

        # Find nearest stored context
        sims = [cosine_sim(novel_vec, context_vecs[c]) for c in range(n_contexts)]
        nearest_idx = int(np.argmax(sims))
        nearest_sim = sims[nearest_idx]

        # Probe novel context
        decoded_novel = unbind(memory, novel_vec)
        scores_novel = token_vecs @ decoded_novel

        # Probe nearest stored context
        decoded_nearest = unbind(memory, context_vecs[nearest_idx])
        scores_nearest = token_vecs @ decoded_nearest

        # Compare: does the novel probe produce a distribution similar to nearest stored?
        # Only over the nearest's relevant tokens
        relevant = [t for t, _ in stored_dists[nearest_idx]]

        if len(relevant) >= 2:
            novel_rel = np.array([scores_novel[t] for t in relevant])
            nearest_rel = np.array([scores_nearest[t] for t in relevant])

            # Normalize
            novel_probs = np.maximum(novel_rel, 0)
            novel_probs /= max(novel_probs.sum(), 1e-12)
            nearest_probs = np.maximum(nearest_rel, 0)
            nearest_probs /= max(nearest_probs.sum(), 1e-12)

            if nearest_probs.std() > 1e-12 and novel_probs.std() > 1e-12:
                sp, _ = stats.spearmanr(nearest_probs, novel_probs)
                if not np.isnan(sp):
                    sp_unseen_vs_nearest.append(float(sp))

        # Novelty ratio: how much of the novel probe's energy goes to
        # tokens NOT in the nearest stored distribution?
        novel_top10 = set(int(t) for t in np.argsort(scores_novel)[::-1][:10])
        nearest_tokens = set(t for t, _ in stored_dists[nearest_idx])
        overlap = len(novel_top10 & nearest_tokens)
        novelty_ratio.append(1.0 - overlap / 10.0)

    return {
        "experiment": "exp3_novel_output",
        "dim": dim,
        "n_contexts": n_contexts,
        "vocab_size": vocab_size,
        "composition_tests": {
            "composed_key_spearman_mean": round(float(np.mean(sp_composed)), 4) if sp_composed else 0,
            "composed_key_spearman_std": round(float(np.std(sp_composed)), 4) if sp_composed else 0,
            "composed_key_l1_mean": round(float(np.mean(l1_composed)), 4),
            "addition_spearman_mean": round(float(np.mean(sp_addition)), 4) if sp_addition else 0,
            "addition_spearman_std": round(float(np.std(sp_addition)), 4) if sp_addition else 0,
            "addition_l1_mean": round(float(np.mean(l1_addition)), 4),
        },
        "unseen_context_tests": {
            "n_unseen": n_unseen,
            "spearman_vs_nearest_stored_mean": round(float(np.mean(sp_unseen_vs_nearest)), 4) if sp_unseen_vs_nearest else 0,
            "novelty_ratio_mean": round(float(np.mean(novelty_ratio)), 4),
            "novelty_ratio_std": round(float(np.std(novelty_ratio)), 4),
        },
    }


# =========================================================================
# Experiment 4: SCALING — How does generalization degrade?
# =========================================================================

def exp4_scaling(
    dim: int = 4096,
    n_context_range: list[int] = None,
    vocab_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Sweep n_contexts and measure generalization quality at each scale.
    Uses the interpolation test from exp1 (alpha=0.5) as the metric."""
    if n_context_range is None:
        n_context_range = [25, 50, 100, 200, 500]

    results = []
    for n_ctx in n_context_range:
        print(f"  Scaling sweep: n_contexts={n_ctx}...", end=" ", flush=True)
        t0 = time.perf_counter()

        rng = np.random.default_rng(seed)
        token_vecs = np.vstack([symbol(rng, dim) for _ in range(vocab_size)])
        context_vecs = np.vstack([symbol(rng, dim) for _ in range(n_ctx)])

        n_cont = 4
        memory = np.zeros(dim, dtype=np.float32)
        stored_dists: list[list[tuple[int, float]]] = []

        for c_idx in range(n_ctx):
            token_indices = rng.choice(vocab_size, size=n_cont, replace=False)
            weights = np.ones(n_cont, dtype=np.float32)
            weights /= np.arange(1, n_cont + 1)
            weights /= weights.sum()
            assignments = [(int(t), float(w)) for t, w in zip(token_indices, weights)]
            stored_dists.append(assignments)
            for token_idx, weight in zip(token_indices, weights):
                binding = bind(context_vecs[c_idx], token_vecs[token_idx])
                memory += weight * binding

        # Interpolation test (alpha=0.5)
        n_tests = 50
        sp_vals = []
        l1_vals = []
        direct_top1 = 0
        direct_total = 0

        for _ in range(n_tests):
            i, j = rng.choice(n_ctx, size=2, replace=False)
            blended = 0.5 * context_vecs[i] + 0.5 * context_vecs[j]
            blended /= np.linalg.norm(blended)

            gt_dist = np.zeros(vocab_size, dtype=np.float32)
            for tok, w in stored_dists[i]:
                gt_dist[tok] += 0.5 * w
            for tok, w in stored_dists[j]:
                gt_dist[tok] += 0.5 * w

            decoded = unbind(memory, blended)
            scores = token_vecs @ decoded

            # Top-1: does the HRR top prediction match the ground truth top?
            gt_top = int(np.argmax(gt_dist))
            hrr_top = int(np.argmax(scores))
            direct_total += 1
            if gt_top == hrr_top:
                direct_top1 += 1

            relevant = sorted(set(t for t, _ in stored_dists[i]) | set(t for t, _ in stored_dists[j]))
            gt_rel = np.array([gt_dist[t] for t in relevant])
            hrr_rel = np.array([scores[t] for t in relevant])
            hrr_probs = np.maximum(hrr_rel, 0)
            hrr_probs /= max(hrr_probs.sum(), 1e-12)
            gt_probs = gt_rel / max(gt_rel.sum(), 1e-12)

            if gt_probs.std() > 1e-12 and hrr_probs.std() > 1e-12:
                sp, _ = stats.spearmanr(gt_probs, hrr_probs)
                if not np.isnan(sp):
                    sp_vals.append(float(sp))

            l1_vals.append(float(np.abs(gt_probs - hrr_probs).sum()))

        elapsed = time.perf_counter() - t0
        r = {
            "n_contexts": n_ctx,
            "generalization_spearman": round(float(np.mean(sp_vals)), 4) if sp_vals else 0,
            "generalization_spearman_std": round(float(np.std(sp_vals)), 4) if sp_vals else 0,
            "generalization_l1": round(float(np.mean(l1_vals)), 4),
            "interpolated_top1": round(direct_top1 / max(direct_total, 1), 4),
            "elapsed_s": round(elapsed, 2),
        }
        results.append(r)
        print(f"spearman={r['generalization_spearman']:.4f}, "
              f"top1={r['interpolated_top1']:.4f}, "
              f"l1={r['generalization_l1']:.4f} ({elapsed:.1f}s)")

    return {
        "experiment": "exp4_scaling",
        "dim": dim,
        "vocab_size": vocab_size,
        "results": results,
    }


def run_p2_experiment() -> dict[str, Any]:
    print("=" * 70)
    print("P2 PROBABILISTIC LANGUAGE: Generalization, Composition, Novel Output")
    print("=" * 70)

    all_results: dict[str, Any] = {}
    seeds = [42, 17, 99]

    # --- Experiment 1: Generalization (interpolation) ---
    print("\n--- Exp 1: Generalization via interpolation ---")
    exp1_seeds = []
    for s in seeds:
        print(f"  seed={s}...", end=" ", flush=True)
        t0 = time.perf_counter()
        r = exp1_generalization(seed=s)
        exp1_seeds.append(r)
        print(f"done ({time.perf_counter()-t0:.1f}s)")

    # Aggregate across seeds
    alphas = sorted(exp1_seeds[0]["results_by_alpha"].keys())
    print(f"\n  {'alpha':>6} {'spearman':>10} {'l1':>8} {'kl':>8}")
    print(f"  {'-----':>6} {'--------':>10} {'------':>8} {'------':>8}")
    for alpha in alphas:
        sp_vals = [s["results_by_alpha"][alpha]["spearman_mean"] for s in exp1_seeds]
        l1_vals = [s["results_by_alpha"][alpha]["l1_mean"] for s in exp1_seeds]
        kl_vals = [s["results_by_alpha"][alpha]["kl_mean"] for s in exp1_seeds]
        print(f"  {alpha:>6.1f} {np.mean(sp_vals):>10.4f} {np.mean(l1_vals):>8.4f} {np.mean(kl_vals):>8.4f}")
    all_results["exp1"] = exp1_seeds

    # --- Experiment 2: Composition (2-hop chaining) ---
    print("\n--- Exp 2: Composition via 2-hop chaining ---")
    exp2_seeds = []
    for s in seeds:
        print(f"  seed={s}...", end=" ", flush=True)
        t0 = time.perf_counter()
        r = exp2_composition(seed=s)
        exp2_seeds.append(r)
        print(f"top1={r['top1_accuracy']:.4f}, top3={r['top3_accuracy']:.4f}, "
              f"top5={r['top5_accuracy']:.4f}, spearman={r['spearman_mean']:.4f} "
              f"({time.perf_counter()-t0:.1f}s)")
    all_results["exp2"] = exp2_seeds

    # --- Experiment 3: Novel output ---
    print("\n--- Exp 3: Novel output generation ---")
    exp3_seeds = []
    for s in seeds:
        print(f"  seed={s}...", end=" ", flush=True)
        t0 = time.perf_counter()
        r = exp3_novel_output(seed=s)
        exp3_seeds.append(r)
        comp = r["composition_tests"]
        unseen = r["unseen_context_tests"]
        print(f"composed_sp={comp['composed_key_spearman_mean']:.4f}, "
              f"addition_sp={comp['addition_spearman_mean']:.4f}, "
              f"unseen_vs_nearest={unseen['spearman_vs_nearest_stored_mean']:.4f}, "
              f"novelty={unseen['novelty_ratio_mean']:.4f} "
              f"({time.perf_counter()-t0:.1f}s)")
    all_results["exp3"] = exp3_seeds

    # --- Experiment 4: Scaling ---
    print("\n--- Exp 4: Scaling sweep ---")
    exp4 = exp4_scaling()
    all_results["exp4"] = exp4

    # --- Summary and verdict ---
    print("\n" + "=" * 70)
    print("P2 SUMMARY")
    print("=" * 70)

    # Exp 1 summary
    alpha_05 = [s["results_by_alpha"][0.5]["spearman_mean"] for s in exp1_seeds]
    print(f"  Exp1 (generalization): alpha=0.5 spearman={np.mean(alpha_05):.4f}")

    # Exp 2 summary
    comp_top1 = [s["top1_accuracy"] for s in exp2_seeds]
    comp_top5 = [s["top5_accuracy"] for s in exp2_seeds]
    print(f"  Exp2 (composition):    2-hop top1={np.mean(comp_top1):.4f}, top5={np.mean(comp_top5):.4f}")

    # Exp 3 summary
    comp_sp = [s["composition_tests"]["addition_spearman_mean"] for s in exp3_seeds]
    unseen_sp = [s["unseen_context_tests"]["spearman_vs_nearest_stored_mean"] for s in exp3_seeds]
    novelty = [s["unseen_context_tests"]["novelty_ratio_mean"] for s in exp3_seeds]
    print(f"  Exp3 (novel output):   addition_sp={np.mean(comp_sp):.4f}, "
          f"unseen_vs_nearest={np.mean(unseen_sp):.4f}, "
          f"novelty_ratio={np.mean(novelty):.4f}")

    # Exp 4 summary
    print(f"  Exp4 (scaling):")
    for r in exp4["results"]:
        print(f"    n={r['n_contexts']:>4}: gen_spearman={r['generalization_spearman']:.4f}, "
              f"interpolated_top1={r['interpolated_top1']:.4f}")

    # Verdict
    print("\n--- VERDICT ---")
    reasons = []
    verdict = "SUCCESS"

    gen_sp = float(np.mean(alpha_05))
    if gen_sp >= 0.7:
        reasons.append(f"Generalization WORKS: interpolation spearman={gen_sp:.4f} >= 0.70")
    elif gen_sp >= 0.5:
        verdict = "PARTIAL"
        reasons.append(f"Generalization PARTIAL: interpolation spearman={gen_sp:.4f} (>= 0.50 but < 0.70)")
    else:
        verdict = "FAILED"
        reasons.append(f"Generalization FAILS: interpolation spearman={gen_sp:.4f} < 0.50")

    c_top5 = float(np.mean(comp_top5))
    if c_top5 >= 0.3:
        reasons.append(f"Composition viable: 2-hop top5={c_top5:.4f}")
    else:
        reasons.append(f"Composition weak: 2-hop top5={c_top5:.4f}")

    novelty_r = float(np.mean(novelty))
    reasons.append(f"Novelty ratio: {novelty_r:.4f} (fraction of top-10 tokens NOT in nearest stored dist)")

    for r in reasons:
        try:
            print(f"  - {r}")
        except UnicodeEncodeError:
            print(f"  - {r.encode('ascii', 'replace').decode()}")
    print(f"  Verdict: {verdict}")

    # Save
    output = {
        "experiment": "p2-probabilistic-language",
        "verdict": verdict,
        "all_results": all_results,
        "reasons": reasons,
    }
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "p2_probabilistic_language.json"

    # Need to convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    out_path.write_text(json.dumps(convert(output), indent=2), encoding="utf-8")
    print(f"\n  Results saved to {out_path}")

    return output


if __name__ == "__main__":
    run_p2_experiment()

"""P1 Probabilistic: Scaling D-2849 to larger contexts and vocabularies.

Extends the landmark D-2849 experiment:
- D-2849: n=100 contexts, vocab=200, d=4096 → 99.3% top-1, 0.861 Spearman
- This experiment: n ∈ {100, 200, 500}, vocab ∈ {200, 1000, 5000}, d=4096
- Also tests trigram conditioning: context = bind(prev2, prev1)
"""

from __future__ import annotations

import json
import sys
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


def generate_zipf_weights(n_continuations: int, n_total: int) -> np.ndarray:
    ranks = np.arange(1, n_total + 1)
    weights = 1.0 / ranks
    weights = weights[:n_continuations]
    weights /= weights.sum()
    return weights.astype(np.float32)


def run_p1_condition(
    n_contexts: int,
    vocab_size: int,
    dim: int = 4096,
    n_continuations: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Generate unitary HRR vectors for all vocabulary items
    token_vecs = np.vstack([symbol(rng, dim) for _ in range(vocab_size)])
    context_vecs = np.vstack([symbol(rng, dim) for _ in range(n_contexts)])

    # Build weighted superposition memory
    # Each context maps to n_continuations tokens with Zipf weights
    memory = np.zeros(dim, dtype=np.float32)

    context_assignments: list[list[tuple[int, float]]] = []

    for c_idx in range(n_contexts):
        # Pick n_continuations random tokens (no replacement within context)
        token_indices = rng.choice(vocab_size, size=n_continuations, replace=False)
        weights = generate_zipf_weights(n_continuations, vocab_size)

        context_assignments.append([(int(t), float(w)) for t, w in zip(token_indices, weights)])

        for token_idx, weight in zip(token_indices, weights):
            binding = bind(context_vecs[c_idx], token_vecs[token_idx])
            memory += weight * binding

    # Evaluate: probe each context, rank all tokens
    top1_correct = 0
    top5_correct = 0
    spearman_values = []

    for c_idx, assignments in enumerate(context_assignments):
        # Unbind: probe memory with context vector
        decoded = unbind(memory, context_vecs[c_idx])

        # Score all tokens
        scores = token_vecs @ decoded  # cosine-like since all are unitary

        # Rank by score
        ranked = np.argsort(scores)[::-1]
        ranked_tokens = ranked.tolist()

        # Ground truth: sorted by weight (highest weight = top-1)
        gt_sorted = sorted(assignments, key=lambda x: x[1], reverse=True)
        gt_top_token = gt_sorted[0][0]

        # Top-1 accuracy
        if ranked_tokens[0] == gt_top_token:
            top1_correct += 1

        # Top-5 accuracy
        gt_tokens = {t for t, _ in assignments}
        if any(ranked_tokens[i] in gt_tokens for i in range(min(5, len(ranked_tokens)))):
            top5_correct += 1

        # Spearman rank correlation between HRR scores and ground-truth weights
        gt_weights = np.zeros(vocab_size, dtype=np.float32)
        for token_idx, weight in assignments:
            gt_weights[token_idx] = weight

        # Only consider tokens that are in the ground truth
        gt_token_set = {t for t, _ in assignments}
        gt_ranks = []
        hrr_ranks = []
        for rank_pos, tok in enumerate(ranked_tokens):
            if tok in gt_token_set:
                gt_ranks.append(gt_weights[tok])
                hrr_ranks.append(float(scores[tok]))

        if len(gt_ranks) >= 2:
            sp, _ = stats.spearmanr(gt_ranks, hrr_ranks)
            if not np.isnan(sp):
                spearman_values.append(float(sp))

    top1_acc = top1_correct / n_contexts
    top5_acc = top5_correct / n_contexts
    mean_spearman = float(np.mean(spearman_values)) if spearman_values else 0.0

    return {
        "n_contexts": n_contexts,
        "vocab_size": vocab_size,
        "dim": dim,
        "n_continuations": n_continuations,
        "seed": seed,
        "top1_accuracy": round(top1_acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "mean_spearman": round(mean_spearman, 4),
        "top1_correct": top1_correct,
        "top1_total": n_contexts,
    }


def run_trigram_condition(
    n_contexts: int,
    vocab_size: int,
    dim: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Test trigram conditioning: context = bind(prev2, prev1) → probe returns next token."""
    rng = np.random.default_rng(seed)

    token_vecs = np.vstack([symbol(rng, dim) for _ in range(vocab_size)])

    # Generate trigram sequences
    memory = np.zeros(dim, dtype=np.float32)
    assignments = []

    for c_idx in range(n_contexts):
        # Pick 3 tokens: prev2, prev1, next
        tokens = rng.choice(vocab_size, size=3, replace=False)
        prev2, prev1, next_tok = int(tokens[0]), int(tokens[1]), int(tokens[2])

        # Context = bind(prev2, prev1)
        context_vec = bind(token_vecs[prev2], token_vecs[prev1])

        # Weight = 1.0 (single continuation)
        binding = bind(context_vec, token_vecs[next_tok])
        memory += binding

        assignments.append((prev2, prev1, next_tok))

    # Evaluate
    correct = 0
    for prev2, prev1, expected_next in assignments:
        context_vec = bind(token_vecs[prev2], token_vecs[prev1])
        decoded = unbind(memory, context_vec)
        scores = token_vecs @ decoded
        predicted = int(np.argmax(scores))
        if predicted == expected_next:
            correct += 1

    acc = correct / n_contexts
    return {
        "conditioning": "trigram",
        "n_contexts": n_contexts,
        "vocab_size": vocab_size,
        "dim": dim,
        "seed": seed,
        "top1_accuracy": round(acc, 4),
        "correct": correct,
        "total": n_contexts,
    }


def run_p1_experiment() -> dict[str, Any]:
    print("=== P1 Probabilistic Scaling Experiment ===\n")

    seeds = [42, 17, 99]
    all_results = []

    # Bigram sweep: n_contexts × vocab_size
    for n_ctx in [100, 200, 500]:
        for vocab in [200, 1000, 5000]:
            print(f"Running bigram: n_contexts={n_ctx}, vocab={vocab}...", end=" ", flush=True)
            t0 = time.perf_counter()
            seed_results = []
            for s in seeds:
                r = run_p1_condition(n_contexts=n_ctx, vocab_size=vocab, dim=4096, seed=s)
                seed_results.append(r)
            elapsed = time.perf_counter() - t0

            # Aggregate across seeds
            agg = {
                "conditioning": "bigram",
                "n_contexts": n_ctx,
                "vocab_size": vocab,
                "dim": 4096,
                "n_seeds": len(seeds),
                "top1_mean": round(float(np.mean([r["top1_accuracy"] for r in seed_results])), 4),
                "top1_std": round(float(np.std([r["top1_accuracy"] for r in seed_results])), 4),
                "top5_mean": round(float(np.mean([r["top5_accuracy"] for r in seed_results])), 4),
                "spearman_mean": round(float(np.mean([r["mean_spearman"] for r in seed_results])), 4),
                "spearman_std": round(float(np.std([r["mean_spearman"] for r in seed_results])), 4),
                "elapsed_s": round(elapsed, 2),
                "seeds": seed_results,
            }
            all_results.append(agg)
            print(f"top1={agg['top1_mean']:.4f}±{agg['top1_std']:.4f}, "
                  f"top5={agg['top5_mean']:.4f}, "
                  f"spearman={agg['spearman_mean']:.4f} ({elapsed:.1f}s)")

    # Trigram sweep
    print("\n--- Trigram conditioning ---")
    for n_ctx in [100, 200, 500]:
        for vocab in [200, 1000]:
            print(f"Running trigram: n_contexts={n_ctx}, vocab={vocab}...", end=" ", flush=True)
            t0 = time.perf_counter()
            seed_results = []
            for s in seeds:
                r = run_trigram_condition(n_contexts=n_ctx, vocab_size=vocab, dim=4096, seed=s)
                seed_results.append(r)
            elapsed = time.perf_counter() - t0

            agg = {
                "conditioning": "trigram",
                "n_contexts": n_ctx,
                "vocab_size": vocab,
                "dim": 4096,
                "n_seeds": len(seeds),
                "top1_mean": round(float(np.mean([r["top1_accuracy"] for r in seed_results])), 4),
                "top1_std": round(float(np.std([r["top1_accuracy"] for r in seed_results])), 4),
                "elapsed_s": round(elapsed, 2),
                "seeds": seed_results,
            }
            all_results.append(agg)
            print(f"top1={agg['top1_mean']:.4f}±{agg['top1_std']:.4f} ({elapsed:.1f}s)")

    # Summary table
    print("\n=== SUMMARY TABLE ===")
    print(f"{'Condition':<15} {'n_ctx':>6} {'vocab':>6} {'top1':>8} {'±std':>7} {'top5':>8} {'spear':>7}")
    print("-" * 65)
    for r in all_results:
        cond = r["conditioning"]
        top5 = r.get("top5_mean", "n/a")
        spear = r.get("spearman_mean", "n/a")
        top5_str = f"{top5:.4f}" if isinstance(top5, float) else top5
        spear_str = f"{spear:.4f}" if isinstance(spear, float) else spear
        print(f"{cond:<15} {r['n_contexts']:>6} {r['vocab_size']:>6} "
              f"{r['top1_mean']:>8.4f} {r['top1_std']:>7.4f} {top5_str:>8} {spear_str:>7}")

    # Verdict
    print("\n=== VERDICT ===")
    d2849_baseline = all_results[0]  # n=100, vocab=200
    bigram_500 = [r for r in all_results if r["conditioning"] == "bigram" and r["n_contexts"] == 500]
    verdict = "SUCCESS"
    reasons = []

    if d2849_baseline["top1_mean"] < 0.95:
        verdict = "FAILED"
        reasons.append(f"Baseline top1={d2849_baseline['top1_mean']:.4f} < 0.95 (D-2849 replication failed)")
    else:
        reasons.append(f"Baseline replicated: top1={d2849_baseline['top1_mean']:.4f} >= 0.95")

    if bigram_500:
        b = bigram_500[0]
        if b["top1_mean"] < 0.95:
            verdict = "PARTIAL" if verdict != "FAILED" else verdict
            reasons.append(f"n=500 top1={b['top1_mean']:.4f} < 0.95 target")
        else:
            reasons.append(f"n=500 top1={b['top1_mean']:.4f} >= 0.95 target met")

    trigram_results = [r for r in all_results if r["conditioning"] == "trigram"]
    if trigram_results:
        best_trigram = max(trigram_results, key=lambda r: r["top1_mean"])
        reasons.append(f"Best trigram top1={best_trigram['top1_mean']:.4f} (n={best_trigram['n_contexts']}, v={best_trigram['vocab_size']})")

    for r in reasons:
        try:
            print(f"  - {r}")
        except UnicodeEncodeError:
            print(f"  - {r.encode('ascii', 'replace').decode()}")

    # Save
    output = {
        "experiment": "p1-probabilistic-scale",
        "verdict": verdict,
        "results": all_results,
        "reasons": reasons,
    }
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "p1_probabilistic_scale.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n  Results saved to {out_path}")

    return output


if __name__ == "__main__":
    run_p1_experiment()

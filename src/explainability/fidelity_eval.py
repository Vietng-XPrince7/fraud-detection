"""Paired hard deletion, retention, random controls, and full-history ablation."""

from __future__ import annotations

from dataclasses import replace
from math import exp
from typing import Collection, Sequence

import numpy as np
import torch

from src.explainability.gnn_explainer import Explanation, batch_logit
from src.graph.temporal_sampler import DisjointCausalBatch
from src.models.gnn_aml import DirectedMultigraphGNN


def filter_history(batch: DisjointCausalBatch, tx_ids: Collection[int], *,
                   retain: bool = False) -> DisjointCausalBatch:
    """Remove or retain every sampled MP edge belonging to the named transactions."""
    ids = batch.edge_orig_tx_id.new_tensor(list(tx_ids))
    keep = torch.isin(batch.edge_orig_tx_id, ids, invert=not retain)
    return replace(batch, edge_index=batch.edge_index[:, keep], edge_attr=batch.edge_attr[keep],
                   edge_orig_tx_id=batch.edge_orig_tx_id[keep], edge_ts_epoch=batch.edge_ts_epoch[keep],
                   edge_tx_seq=batch.edge_tx_seq[keep])


def probability(logit: float) -> float:
    z = exp(-abs(logit))
    return 1 / (1 + z) if logit >= 0 else z / (1 + z)


@torch.no_grad()
def evaluate_fidelity(model: DirectedMultigraphGNN, batch: DisjointCausalBatch,
                      explanation: Explanation, k_list: Sequence[int], *,
                      random_trials: int = 20, seed: int = 42) -> dict:
    """Evaluate one explanation using raw sigmoid probabilities and signed logit drops."""
    if not k_list or min(k_list) < 1 or random_trials < 2:
        raise ValueError("Use positive k values and at least two random trials.")
    history = set(batch.edge_orig_tx_id.tolist())
    ranked = [edge["orig_tx_id"] for edge in explanation.top_k_edges]
    if explanation.status == "explained" and len(ranked) < min(max(k_list), len(history)):
        raise ValueError("Explanation does not contain enough ranked transactions for the requested k.")

    full_logit = explanation.full_logit
    full_p = probability(full_logit)
    cache = {frozenset(): full_logit}
    was_training = model.training
    model.eval()

    def score(removed: Collection[int]) -> float:
        key = frozenset(removed)
        if key not in cache:
            cache[key] = float(batch_logit(model, filter_history(batch, key)))
        return cache[key]

    try:
        empty_logit = score(history)
        result = {
            "full_probability": full_p,
            "full_logit": full_logit,
            "empty_probability": probability(empty_logit),
            "empty_logit": empty_logit,
            "empty_delta_probability": full_p - probability(empty_logit),
            "empty_delta_logit": full_logit - empty_logit,
            "by_k": [],
        }
        if explanation.status == "self_loop" and history:
            return result  # No ranked explanation for a self-loop with history.

        candidates = sorted(history)
        for k in sorted(set(k_list)):
            effective = min(k, len(candidates))
            top = set(ranked[:effective])
            deleted = score(top)
            retained = score(history - top)
            trial_seeds = np.random.SeedSequence([seed, explanation.target["orig_tx_id"], k]).spawn(random_trials)
            random_logits = [score(np.random.default_rng(trial_seed).choice(candidates, size=effective, replace=False))
                             for trial_seed in trial_seeds]
            random_drops = [full_p - probability(logit) for logit in random_logits]
            random_mean = float(np.mean(random_drops))
            deletion_drop = full_p - probability(deleted)
            result["by_k"].append({
                "k": k,
                "effective_k": effective,
                "fidelity_plus": deletion_drop,
                "fidelity_minus": full_p - probability(retained),
                "fidelity_plus_logit": full_logit - deleted,
                "fidelity_minus_logit": full_logit - retained,
                "random_deletion_mean": random_mean,
                "random_deletion_std": float(np.std(random_drops, ddof=1)),
                "random_deletion_logit_mean": full_logit - float(np.mean(random_logits)),
                "random_deletion_logit_std": float(np.std(random_logits, ddof=1)),
                "delta_fidelity_vs_random": deletion_drop - random_mean,
                "delta_fidelity_vs_random_logit": float(np.mean(random_logits)) - deleted,
            })
        return result
    finally:
        model.train(was_training)


def _paired_ci(deltas: np.ndarray, seed: int, draws: int = 2000) -> list[float] | None:
    if len(deltas) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(deltas, (draws, len(deltas)), replace=True).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize_fidelity(samples: Sequence[dict], k_list: Sequence[int], *, seed: int = 42) -> dict:
    """Aggregate alert-level pairs separately for ACH and non-ACH."""
    summary = {}
    for group in ("all", "ACH", "non-ACH"):
        selected = [sample for sample in samples if group == "all" or group == sample["payment_slice"]]
        evaluations = [sample["fidelity"] for sample in selected]
        by_k = {}
        for k in sorted(set(k_list)):
            rows = [row for evaluation in evaluations for row in evaluation["by_k"] if row["k"] == k]
            metrics = {name: float(np.mean([r[name] for r in rows])) for name in rows[0]
                       if name != "k"} if rows else {}
            by_k[str(k)] = {
                "n": len(rows), "n_at_requested_k": sum(row["effective_k"] == k for row in rows),
                **metrics,
                "delta_fidelity_vs_random_ci95": _paired_ci(
                    np.array([row["delta_fidelity_vs_random"] for row in rows]), seed),
                "delta_fidelity_vs_random_logit_ci95": _paired_ci(
                    np.array([row["delta_fidelity_vs_random_logit"] for row in rows]), seed),
            }
        summary[group] = {
            "n": len(evaluations),
            "n_with_history": sum(sample["n_history_transactions"] > 0 for sample in selected),
            "n_explained": sum(sample["explanation_status"] == "explained" for sample in selected),
            "empty_subgraph_ablation": {
                name: float(np.mean([r[name] for r in evaluations])) if evaluations else None
                for name in ("full_probability", "empty_probability", "empty_delta_probability", "empty_delta_logit")
            },
            "by_k": by_k,
        }
    return summary

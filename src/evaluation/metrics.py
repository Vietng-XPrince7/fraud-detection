"""
Detection metrics for V2 AML models:
- PR-AUC, ROC-AUC, and 95% Bootstrap CI on Test
- Recall breakdown across ALL 8 real IBM AML typologies + UNPATTERNED [EVAL ONLY]
- non-ACH slice check to audit Payment Format shortcut reliance
- Top-50 FN / FP error tables
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import IBM_AML_TYPOLOGIES, UNPATTERNED_TYPOLOGY


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 200,
    seed: int = 42,
) -> List[float]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p = np.asarray(y_score)
    n = len(y)
    if n == 0 or y.sum() == 0 or y.sum() == n:
        return [float("nan"), float("nan")]
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.sum() == 0 or ys.sum() == n:
            continue
        vals.append(float(metric_fn(ys, p[idx])))
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def compute_detection_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return {
            "n_rows": int(len(y)),
            "n_positive": n_pos,
            "pr_auc": None,
            "pr_auc_ci95": [None, None],
            "roc_auc": None,
            "roc_auc_ci95": [None, None],
        }
    pr_auc = float(average_precision_score(y, p))
    roc_auc = float(roc_auc_score(y, p))
    pr_ci = bootstrap_metric_ci(y, p, average_precision_score, n_boot=n_boot, seed=seed)
    roc_ci = bootstrap_metric_ci(y, p, roc_auc_score, n_boot=n_boot, seed=seed)
    return {
        "n_rows": int(len(y)),
        "n_positive": n_pos,
        "pr_auc": round(pr_auc, 6),
        "pr_auc_ci95": [round(pr_ci[0], 6), round(pr_ci[1], 6)],
        "roc_auc": round(roc_auc, 6),
        "roc_auc_ci95": [round(roc_ci[0], 6), round(roc_ci[1], 6)],
    }


def compute_typology_recall(
    preds_df: pd.DataFrame,
    labels_eval_df: pd.DataFrame,
    threshold: float = 0.5,
    score_col: str = "p_cal",
    typologies: Sequence[str] = IBM_AML_TYPOLOGIES,
    unpatterned_label: str = UNPATTERNED_TYPOLOGY,
) -> Dict[str, Any]:
    """
    Compute Recall@threshold separately for each of the 8 real IBM AML typologies
    plus UNPATTERNED (strictly EVAL ONLY).
    """
    merged = preds_df[["tx_id", "is_laundering", score_col]].merge(
        labels_eval_df[["tx_id", "primary_typology"]],
        on="tx_id",
        how="left",
    )
    pos = merged.loc[merged["is_laundering"] == 1].copy()
    pos["primary_typology"] = pos["primary_typology"].fillna(unpatterned_label)
    pos["pred_pos"] = (pos[score_col] >= threshold).astype(np.int8)

    all_typs = list(typologies) + [unpatterned_label]
    breakdown: Dict[str, Dict[str, Any]] = {}
    for typ in all_typs:
        sub = pos.loc[pos["primary_typology"] == typ]
        n_total = int(len(sub))
        n_hit = int(sub["pred_pos"].sum()) if n_total > 0 else 0
        breakdown[typ] = {
            "n_total": n_total,
            "n_detected": n_hit,
            "recall": round(float(n_hit / n_total), 6) if n_total > 0 else None,
            "mean_score": round(float(sub[score_col].mean()), 6) if n_total > 0 else None,
        }

    total_pos = int(len(pos))
    total_hit = int(pos["pred_pos"].sum()) if total_pos > 0 else 0
    return {
        "threshold": float(threshold),
        "score_col": score_col,
        "total_laundering": total_pos,
        "reconciled_total": int(sum(v["n_total"] for v in breakdown.values())),
        "overall_recall": round(float(total_hit / total_pos), 6) if total_pos > 0 else None,
        "by_typology": breakdown,
    }


def compute_non_ach_slice_metrics(
    preds_df: pd.DataFrame,
    score_col: str = "p_cal",
    n_boot: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit shortcut reliance on Payment Format == 'ACH' by scoring the non-ACH slice."""
    is_ach = preds_df["payment_format"].astype(str).str.upper() == "ACH"
    ach_df = preds_df.loc[is_ach]
    non_ach_df = preds_df.loc[~is_ach]
    return {
        "ach_slice": compute_detection_metrics(
            ach_df["is_laundering"].to_numpy(), ach_df[score_col].to_numpy(), n_boot=n_boot, seed=seed
        ),
        "non_ach_slice": compute_detection_metrics(
            non_ach_df["is_laundering"].to_numpy(), non_ach_df[score_col].to_numpy(), n_boot=n_boot, seed=seed
        ),
    }


def extract_top_error_tables(
    preds_df: pd.DataFrame,
    score_col: str = "p_cal",
    top_n: int = 50,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract Top-N False Negatives (lowest score among positives) and False Positives."""
    cols = [c for c in ["tx_id", "timestamp_str", "payment_format", "amount_paid_usd", "is_laundering", score_col] if c in preds_df.columns]
    pos = preds_df.loc[preds_df["is_laundering"] == 1, cols].sort_values(score_col, ascending=True).head(top_n)
    neg = preds_df.loc[preds_df["is_laundering"] == 0, cols].sort_values(score_col, ascending=False).head(top_n)
    return {
        "top_fn": pos.to_dict(orient="records"),
        "top_fp": neg.to_dict(orient="records"),
    }


"""
Fair 1-to-1 comparison report across XGBoost, GNN, and Fusion on the exact same Test rows.

Compares:
1. Overall PR-AUC (95% Bootstrap CI) & ROC-AUC.
2. ACH vs non-ACH slice PR-AUC & ROC-AUC (shortcut check).
3. 8-Typology Recall + UNPATTERNED (at threshold 0.5 & daily_k=100 prob_x_log1p_amount).
4. Priority Triage (prob_x_log1p_amount) at daily_k = 50, 100, 200.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import pandas as pd

from src.config import IBM_AML_TYPOLOGIES, UNPATTERNED_TYPOLOGY
from src.evaluation.metrics import (
    compute_detection_metrics,
    compute_non_ach_slice_metrics,
    compute_typology_recall,
)
from src.triage.capacity_eval import evaluate_triage_budget
from src.triage.priority_ranker import select_daily_top_k


def _typology_recall_at_k(
    preds_df: pd.DataFrame,
    labels_eval_df: pd.DataFrame,
    daily_k: int,
    formula: str = "prob_x_log1p_amount",
    score_col: str = "p_cal",
    typologies: Sequence[str] = IBM_AML_TYPOLOGIES,
    unpatterned_label: str = UNPATTERNED_TYPOLOGY,
) -> Dict[str, Any]:
    if len(labels_eval_df) == 0:
        return {}
    ranked = select_daily_top_k(preds_df, daily_k=daily_k, formula=formula, score_col=score_col)
    merged = ranked[["tx_id", "is_laundering", "is_alert"]].merge(
        labels_eval_df[["tx_id", "primary_typology"]],
        on="tx_id",
        how="left",
    )
    pos = merged.loc[merged["is_laundering"] == 1].copy()
    pos["primary_typology"] = pos["primary_typology"].fillna(unpatterned_label)

    by_typ: Dict[str, Dict[str, Any]] = {}
    for typ in list(typologies) + [unpatterned_label]:
        sub = pos.loc[pos["primary_typology"] == typ]
        n_tot = int(len(sub))
        n_hit = int(sub["is_alert"].sum()) if n_tot > 0 else 0
        by_typ[typ] = {
            "n_total": n_tot,
            "n_detected": n_hit,
            "recall": round(n_hit / n_tot, 4) if n_tot > 0 else None,
        }
    return {
        "daily_k": daily_k,
        "overall_recall": round(float(pos["is_alert"].mean()), 4) if len(pos) else None,
        "by_typology": by_typ,
    }


def build_model_comparison_report(
    model_preds: Dict[str, pd.DataFrame],
    labels_eval_df: pd.DataFrame,
    daily_budgets: Sequence[int] = (50, 100, 200),
    c_review_usd: float = 25.0,
    n_boot: int = 200,
    seed: int = 42,
    typologies: Sequence[str] = IBM_AML_TYPOLOGIES,
    unpatterned_label: str = UNPATTERNED_TYPOLOGY,
) -> Dict[str, Any]:
    """Build side-by-side comparison dictionary across all provided models."""
    comparison: Dict[str, Any] = {"models": {}}
    ref_tx_ids = None

    for name, df in model_preds.items():
        ordered = df.sort_values("tx_id", kind="mergesort").reset_index(drop=True)
        if ref_tx_ids is None:
            ref_tx_ids = ordered["tx_id"].to_numpy()
        else:
            assert (ordered["tx_id"].to_numpy() == ref_tx_ids).all(), (
                f"Model {name!r} Test tx_ids do not match reference set for 1-to-1 comparison!"
            )

        y = ordered["is_laundering"].to_numpy()
        p = ordered["p_cal"].to_numpy()

        overall = compute_detection_metrics(y, p, n_boot=n_boot, seed=seed)
        slices = compute_non_ach_slice_metrics(ordered, score_col="p_cal", n_boot=min(n_boot, 100), seed=seed)
        typ_05 = (
            compute_typology_recall(
                ordered,
                labels_eval_df,
                threshold=0.5,
                score_col="p_cal",
                typologies=typologies,
                unpatterned_label=unpatterned_label,
            )
            if len(labels_eval_df)
            else {}
        )
        triage_rows = [
            evaluate_triage_budget(
                ordered,
                daily_k=int(k),
                formula="prob_x_log1p_amount",
                c_review_usd=c_review_usd,
                score_col="p_cal",
            )
            for k in daily_budgets
        ]
        mid_k = int(daily_budgets[len(daily_budgets) // 2]) if daily_budgets else 100
        typ_k = _typology_recall_at_k(
            ordered,
            labels_eval_df,
            daily_k=mid_k,
            formula="prob_x_log1p_amount",
            score_col="p_cal",
            typologies=typologies,
            unpatterned_label=unpatterned_label,
        )

        comparison["models"][name] = {
            "overall": overall,
            "ach_vs_non_ach": slices,
            "typology_recall_at_0_5": typ_05,
            f"typology_recall_at_k{mid_k}": typ_k,
            "triage_prob_x_log1p_amount": triage_rows,
        }

    return comparison


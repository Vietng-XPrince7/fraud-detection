"""
Daily capacity-budget evaluation for AML Priority Triage.

Compares 3 `priority_score` ranking formulas under identical top-k alerts/day budgets:
  1. p_cal
  2. p_cal * amount_usd
  3. p_cal * log1p(amount_usd)

Reports:
- Transaction Recall@k
- Amount-Weighted Recall@k
- Precision@k
- Review Cost per True Alert = (total_reviewed * c_review_usd) / TP@k
- Optional assumed FN penalty sensitivity curve (clearly labeled as simulated assumption).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pandas as pd

from src.triage.priority_ranker import RANKING_FORMULAS, select_daily_top_k


def evaluate_triage_budget(
    df: pd.DataFrame,
    daily_k: int,
    formula: str,
    c_review_usd: float = 25.0,
    score_col: str = "p_cal",
    amount_col: str = "amount_paid_usd",
    label_col: str = "is_laundering",
    lambda_penalties: Sequence[float] = (100.0, 500.0, 2000.0),
) -> Dict[str, Any]:
    ranked = select_daily_top_k(
        df,
        daily_k=daily_k,
        formula=formula,
        score_col=score_col,
        amount_col=amount_col,
    )

    alerts = ranked.loc[ranked["is_alert"] == 1]
    y_true = ranked[label_col].to_numpy()
    amt = ranked[amount_col].to_numpy()

    total_reviewed = int(len(alerts))
    n_days = int(ranked["day_utc"].nunique())
    tp = int(alerts[label_col].sum())
    fp = int(total_reviewed - tp)
    total_pos = int(y_true.sum())
    fn = int(total_pos - tp)

    pos_amt_total = float(amt[y_true == 1].sum())
    pos_amt_hit = float(alerts.loc[alerts[label_col] == 1, amount_col].sum())

    tx_recall = float(tp / total_pos) if total_pos > 0 else 0.0
    amt_recall = float(pos_amt_hit / pos_amt_total) if pos_amt_total > 0 else 0.0
    precision = float(tp / total_reviewed) if total_reviewed > 0 else 0.0
    review_cost_total = float(total_reviewed * c_review_usd)
    review_cost_per_tp = float(review_cost_total / tp) if tp > 0 else None

    sensitivity = [
        {
            "assumed_fn_penalty_lambda": float(lam),
            "simulated_total_cost": round(review_cost_total + fn * float(lam), 2),
        }
        for lam in lambda_penalties
    ]

    return {
        "formula": formula,
        "daily_k": int(daily_k),
        "n_days": n_days,
        "total_reviewed": total_reviewed,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_positive": total_pos,
        "tx_recall_at_k": round(tx_recall, 6),
        "amount_weighted_recall_at_k": round(amt_recall, 6),
        "precision_at_k": round(precision, 6),
        "review_cost_usd_total": round(review_cost_total, 2),
        "review_cost_per_true_alert": round(review_cost_per_tp, 2) if review_cost_per_tp is not None else None,
        "assumed_fn_penalty_sensitivity": sensitivity,
    }


def evaluate_all_triage_scenarios(
    df: pd.DataFrame,
    daily_budgets: Sequence[int] = (25, 50, 100, 200),
    c_review_usd: float = 25.0,
    score_col: str = "p_cal",
    amount_col: str = "amount_paid_usd",
    formulas: Sequence[str] = RANKING_FORMULAS,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for k in daily_budgets:
        for formula in formulas:
            results.append(
                evaluate_triage_budget(
                    df,
                    daily_k=int(k),
                    formula=formula,
                    c_review_usd=c_review_usd,
                    score_col=score_col,
                    amount_col=amount_col,
                )
            )
    return results


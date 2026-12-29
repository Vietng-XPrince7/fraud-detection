"""
Priority Triage scoring formulas for AML alert queues.

Terminology guarantee:
    In AML, transaction volume is NOT direct accounting bank loss.
    All ranking scores are named `priority_score` (or `risk_weighted_volume`),
    NEVER `expected_loss`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

RANKING_FORMULAS: Tuple[str, ...] = (
    "prob",
    "prob_x_amount",
    "prob_x_log1p_amount",
)


def compute_priority_score(
    p_cal: np.ndarray,
    amount_usd: np.ndarray,
    formula: str = "prob_x_log1p_amount",
) -> np.ndarray:
    """Compute AML alert priority_score using one of the 3 standard formulas."""
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    amt = np.maximum(np.asarray(amount_usd, dtype=np.float64), 0.0)

    if formula == "prob":
        return p
    if formula == "prob_x_amount":
        return p * amt
    if formula == "prob_x_log1p_amount":
        return p * np.log1p(amt)
    raise ValueError(f"Unknown priority_score formula {formula!r}. Expected one of {RANKING_FORMULAS}.")


def select_daily_top_k(
    df: pd.DataFrame,
    daily_k: int,
    formula: str = "prob_x_log1p_amount",
    score_col: str = "p_cal",
    amount_col: str = "amount_paid_usd",
    ts_col: str = "ts_epoch",
) -> pd.DataFrame:
    """
    Rank transactions within each UTC day by `priority_score` descending and mark
    top-k alerts per day (`is_alert = 1`).
    """
    if daily_k <= 0:
        raise ValueError("daily_k must be a positive integer.")

    out = df.copy()
    out["priority_score"] = compute_priority_score(
        out[score_col].to_numpy(dtype=np.float64),
        out[amount_col].to_numpy(dtype=np.float64),
        formula=formula,
    )
    out["day_utc"] = pd.to_datetime(out[ts_col].to_numpy(dtype=np.int64), unit="s", utc=True).strftime("%Y-%m-%d")
    out["rank_in_day"] = (
        out.groupby("day_utc", sort=False)["priority_score"]
        .rank(method="first", ascending=False)
        .astype(np.int64)
    )
    out["is_alert"] = (out["rank_in_day"] <= daily_k).astype(np.int8)
    return out


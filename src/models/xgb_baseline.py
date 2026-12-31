"""
Branch A — XGBoost Baseline on strictly past 1-hop & velocity features.

Produces:
- Temporal expanding-window OOF predictions strictly inside Train (for leak-free calibration).
- Final XGBoost model trained on full Train with early stopping on Val (eval_metric='aucpr').
- Feature importance rankings (gain & weight) to inspect Payment Format shortcut reliance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


def _scale_pos_weight(y: np.ndarray) -> float:
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return float(neg / pos) if pos > 0 else 1.0


def generate_temporal_oof(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int = 5,
    xgb_params: Dict[str, Any] | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate strictly chronological expanding-window OOF probabilities inside Train.

    Returns:
        (oof_proba, valid_mask) where valid_mask marks rows that received an OOF prediction
        (the earliest chunk used only as initial train fold has valid_mask=False).
    """
    n = len(X_train)
    oof_proba = np.full(n, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    base_params = dict(xgb_params or {})
    base_params.setdefault("n_estimators", 200)
    base_params.setdefault("max_depth", 6)
    base_params.setdefault("learning_rate", 0.05)
    base_params.setdefault("subsample", 0.8)
    base_params.setdefault("colsample_bytree", 0.8)
    base_params.setdefault("eval_metric", "aucpr")
    base_params.setdefault("random_state", seed)
    base_params.setdefault("tree_method", "hist")

    splitter = TimeSeriesSplit(n_splits=max(2, n_splits))
    for fold_i, (tr_idx, va_idx) in enumerate(splitter.split(X_train), start=1):
        y_tr = y_train[tr_idx]
        y_va = y_train[va_idx]
        if y_tr.sum() == 0 or y_va.sum() == 0:
            logger.warning("[xgb_baseline] OOF fold %d skipped (missing positive labels).", fold_i)
            continue
        model = xgb.XGBClassifier(**base_params, scale_pos_weight=_scale_pos_weight(y_tr), n_jobs=-1)
        model.fit(X_train.iloc[tr_idx], y_tr, verbose=False)
        oof_proba[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
        valid_mask[va_idx] = True

    return oof_proba, valid_mask


def train_xgb_baseline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    use_gpu: bool = False,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Train final XGBoost baseline on Train with early stopping on Val."""
    params: Dict[str, Any] = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=seed,
        tree_method="hist",
        scale_pos_weight=_scale_pos_weight(y_train),
        early_stopping_rounds=early_stopping_rounds,
    )
    if use_gpu:
        params["device"] = "cuda"

    model = xgb.XGBClassifier(**params, n_jobs=-1)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    weight_scores = booster.get_score(importance_type="weight")

    feat_cols = list(X_train.columns)
    importance_rows: List[Dict[str, Any]] = []
    for col in feat_cols:
        importance_rows.append({
            "feature": col,
            "gain": round(float(gain_scores.get(col, 0.0)), 4),
            "weight": round(float(weight_scores.get(col, 0.0)), 2),
        })
    importance_rows.sort(key=lambda r: r["gain"], reverse=True)

    meta = {
        "best_iteration": int(getattr(model, "best_iteration", n_estimators - 1)),
        "scale_pos_weight": round(float(params["scale_pos_weight"]), 4),
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "feature_importance": importance_rows,
    }
    return model, meta

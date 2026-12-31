"""
Calibration on temporal OOF predictions (Platt Scaling vs Isotonic Regression)
and optional 2-3 parameter Logistic Regression Fusion (XGBoost + GNN logits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

_EPS = 1e-6


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(p_clip / (1.0 - p_clip))


def reliability_diagram_bins(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> List[Dict[str, Any]]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        bins.append({
            "bin_low": round(float(lo), 2),
            "bin_high": round(float(hi), 2),
            "count": cnt,
            "mean_pred": round(float(p[mask].mean()), 6),
            "frac_pos": round(float(y[mask].mean()), 6),
        })
    return bins


@dataclass
class CalibratorResult:
    winner: str
    platt_model: LogisticRegression
    isotonic_model: IsotonicRegression
    report: Dict[str, Any]

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.asarray(p_raw, dtype=np.float64)
        if self.winner == "platt":
            return self.platt_model.predict_proba(safe_logit(p).reshape(-1, 1))[:, 1]
        return np.clip(self.isotonic_model.predict(p), 0.0, 1.0)


def fit_and_select_calibrator(
    p_oof: np.ndarray,
    y_oof: np.ndarray,
    p_val: np.ndarray,
    y_val: np.ndarray,
    prefer_monotonic: bool = True,
) -> CalibratorResult:
    """
    Fit Platt Scaling (on logit) and Isotonic Regression strictly on temporal OOF
    predictions from Train, compare on Val (Brier Score, Log-Loss, PR-AUC, Reliability bins).

    When `prefer_monotonic=True` (default, locked after Mốc 2.5), selects Platt Scaling
    as primary calibrator because it is strictly monotonic and preserves 100% of PR-AUC
    (avoiding Isotonic's top-tail plateau ties, which cost -0.0226 PR-AUC on HI-Small).
    Isotonic metrics are still computed and reported for transparency.
    """
    valid = np.isfinite(p_oof)
    p_tr = np.asarray(p_oof[valid], dtype=np.float64)
    y_tr = np.asarray(y_oof[valid], dtype=np.int8)
    p_va = np.asarray(p_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.int8)

    if len(y_tr) == 0 or y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
        raise ValueError("Temporal OOF predictions must contain both positive and negative classes.")

    # Fit Platt Scaling
    platt = LogisticRegression(C=1.0, max_iter=1000)
    platt.fit(safe_logit(p_tr).reshape(-1, 1), y_tr)
    p_val_platt = platt.predict_proba(safe_logit(p_va).reshape(-1, 1))[:, 1]

    # Fit Isotonic Regression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_tr, y_tr)
    p_val_iso = np.clip(iso.predict(p_va), 0.0, 1.0)

    def _eval(name: str, p_hat: np.ndarray) -> Dict[str, Any]:
        p_c = np.clip(p_hat, _EPS, 1.0 - _EPS)
        return {
            "method": name,
            "brier_score": round(float(brier_score_loss(y_va, p_hat)), 8),
            "log_loss": round(float(log_loss(y_va, p_c, labels=[0, 1])), 8),
            "pr_auc": round(float(average_precision_score(y_va, p_hat)), 6) if y_va.sum() > 0 else None,
            "reliability_bins": reliability_diagram_bins(y_va, p_hat),
        }

    raw_stats = _eval("raw_uncalibrated", p_va)
    platt_stats = _eval("platt", p_val_platt)
    iso_stats = _eval("isotonic", p_val_iso)

    # Default to strictly monotonic Platt to preserve PR-AUC / triage ranking
    platt_key = (platt_stats["brier_score"], platt_stats["log_loss"])
    iso_key = (iso_stats["brier_score"], iso_stats["log_loss"])
    brier_winner = "platt" if platt_key <= iso_key else "isotonic"
    winner = "platt" if prefer_monotonic else brier_winner

    report = {
        "n_oof_rows": int(len(y_tr)),
        "n_oof_positive": int(y_tr.sum()),
        "winner": winner,
        "selection_policy": "prefer_monotonic_platt" if prefer_monotonic else "lowest_brier",
        "brier_winner": brier_winner,
        "val_metrics": {
            "raw": raw_stats,
            "platt": platt_stats,
            "isotonic": iso_stats,
        },
    }
    return CalibratorResult(
        winner=winner,
        platt_model=platt,
        isotonic_model=iso,
        report=report,
    )


def fit_optional_fusion(
    p_xgb_val: np.ndarray,
    p_gnn_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[LogisticRegression, Dict[str, Any]]:
    """
    Fit a minimal 2-feature LogisticRegression fusion on [logit(p_xgb), logit(p_gnn)].
    Returns (fusion_model, summary_report) with keep_fusion decision flag based on Val PR-AUC & Brier.
    """
    X_va = np.column_stack([safe_logit(p_xgb_val), safe_logit(p_gnn_val)])
    y_va = np.asarray(y_val, dtype=np.int8)

    fusion = LogisticRegression(C=1.0, max_iter=1000)
    fusion.fit(X_va, y_va)
    p_fus = fusion.predict_proba(X_va)[:, 1]

    pr_xgb = float(average_precision_score(y_va, p_xgb_val))
    pr_gnn = float(average_precision_score(y_va, p_gnn_val))
    pr_fus = float(average_precision_score(y_va, p_fus))

    brier_xgb = float(brier_score_loss(y_va, p_xgb_val))
    brier_gnn = float(brier_score_loss(y_va, p_gnn_val))
    brier_fus = float(brier_score_loss(y_va, p_fus))

    keep_fusion = pr_fus > max(pr_xgb, pr_gnn)
    report = {
        "weights": {
            "w_logit_xgb": round(float(fusion.coef_[0][0]), 6),
            "w_logit_gnn": round(float(fusion.coef_[0][1]), 6),
            "intercept": round(float(fusion.intercept_[0]), 6),
        },
        "val_pr_auc": {
            "xgb": round(pr_xgb, 6),
            "gnn": round(pr_gnn, 6),
            "fusion": round(pr_fus, 6),
        },
        "val_brier": {
            "xgb": round(brier_xgb, 8),
            "gnn": round(brier_gnn, 8),
            "fusion": round(brier_fus, 8),
        },
        "keep_fusion": bool(keep_fusion),
    }
    return fusion, report

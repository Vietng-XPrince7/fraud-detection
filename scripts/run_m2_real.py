"""
Mốc 2.5 — Full local CPU execution & profiling of Mốc 2 (XGBoost + Calibration + Triage)
on real IBM AML HI-Small (5,077,237 rows, 2022-09-01 .. 2022-09-10).

Outputs:
  - reports/v2/m2_xgb_real/summary.json
  - reports/v2/m2_xgb_real/fx_rates_train.json
  - data/processed/hi_small_xgb/{xgb_model.json,calibrator.joblib,xgb_preds_*.parquet}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from src.config import IBM_AML_TYPOLOGIES, UNPATTERNED_TYPOLOGY, load_config
from src.data.temporal_split import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL
from src.evaluation.metrics import (
    compute_detection_metrics,
    compute_non_ach_slice_metrics,
    compute_typology_recall,
    extract_top_error_tables,
)
from src.features.fx_converter import FXConverter
from src.features.past_entity_features import compute_past_entity_features, fit_categorical_vocabs
from src.models.calibrate_fusion import fit_and_select_calibrator, reliability_diagram_bins, safe_logit
from src.models.xgb_baseline import generate_temporal_oof, train_xgb_baseline
from src.triage.capacity_eval import evaluate_all_triage_scenarios
from src.triage.priority_ranker import select_daily_top_k

DATA_DIR = Path("data/processed/hi_small_check")
ART_DIR = Path("data/processed/hi_small_xgb")
REP_DIR = Path("reports/v2/m2_xgb_real")


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _typology_recall_at_alerts(
    preds_df: pd.DataFrame,
    labels_eval_df: pd.DataFrame,
    daily_k: int,
    formula: str = "prob_x_log1p_amount",
    score_col: str = "p_cal",
) -> Dict[str, Any]:
    ranked = select_daily_top_k(preds_df, daily_k=daily_k, formula=formula, score_col=score_col)
    merged = ranked[["tx_id", "is_laundering", "is_alert"]].merge(
        labels_eval_df[["tx_id", "primary_typology"]],
        on="tx_id",
        how="left",
    )
    pos = merged.loc[merged["is_laundering"] == 1].copy()
    pos["primary_typology"] = pos["primary_typology"].fillna(UNPATTERNED_TYPOLOGY)

    by_typ: Dict[str, Dict[str, Any]] = {}
    for typ in list(IBM_AML_TYPOLOGIES) + [UNPATTERNED_TYPOLOGY]:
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
        "formula": formula,
        "total_laundering": int(len(pos)),
        "total_detected": int(pos["is_alert"].sum()),
        "overall_recall": round(float(pos["is_alert"].mean()), 4) if len(pos) else None,
        "by_typology": by_typ,
    }


def _cal_summary(name: str, y_true: np.ndarray, p_pred: np.ndarray) -> Dict[str, Any]:
    p_c = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    return {
        "name": name,
        "brier": round(float(brier_score_loss(y_true, p_pred)), 8),
        "log_loss": round(float(log_loss(y_true, p_c, labels=[0, 1])), 8),
        "pr_auc": round(float(average_precision_score(y_true, p_pred)), 6),
        "mean_p": round(float(np.mean(p_pred)), 6),
        "actual_base_rate": round(float(np.mean(y_true)), 6),
        "p_max": round(float(np.max(p_pred)), 6),
        "p_p99": round(float(np.percentile(p_pred, 99)), 6),
        "reliability_bins": reliability_diagram_bins(y_true, p_pred, n_bins=10),
    }


def main() -> None:
    cfg = load_config("configs/v2_aml.yaml")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, Dict[str, float]] = {}

    t0 = time.perf_counter()
    print(f"[M2.5] Loading {DATA_DIR / 'transactions.parquet'} ... (RSS={_rss_mb()} MB)", flush=True)
    tx_df = pd.read_parquet(DATA_DIR / "transactions.parquet")
    tx_df = tx_df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    labels_eval_df = pd.read_parquet(DATA_DIR / "pattern_labels_eval.parquet")
    timings["load_parquet"] = {"sec": round(time.perf_counter() - t0, 2), "rss_mb": _rss_mb()}
    print(f"[M2.5] Loaded {len(tx_df):,} rows in {timings['load_parquet']['sec']}s (RSS={_rss_mb()} MB)", flush=True)

    train_mask = (tx_df["split"] == SPLIT_TRAIN).to_numpy()
    val_mask = (tx_df["split"] == SPLIT_VAL).to_numpy()
    test_mask = (tx_df["split"] == SPLIT_TEST).to_numpy()
    train_df = tx_df.loc[train_mask]

    # Step 1: FX Converter (Train only)
    t = time.perf_counter()
    fx = FXConverter(base_currency=cfg.features.base_currency).fit(train_df)
    fx.save(REP_DIR / "fx_rates_train.json")
    fx.save(ART_DIR / "fx_rates_train.json")
    cat_vocabs = fit_categorical_vocabs(train_df)
    pay_counts = train_df["payment_currency"].astype(str).value_counts().to_dict()
    recv_counts = train_df["receiving_currency"].astype(str).value_counts().to_dict()
    fx_support = {
        c: {
            "usd_rate": fx.rates_to_usd_[c],
            "train_pay_count": int(pay_counts.get(c, 0)),
            "train_recv_count": int(recv_counts.get(c, 0)),
            "is_fallback": c in fx.fallback_currencies_,
        }
        for c in sorted(fx.rates_to_usd_.keys())
    }
    timings["fx_converter"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}
    print(f"[M2.5] FX fit done in {timings['fx_converter']['sec']}s | fallbacks={fx.fallback_currencies_} (RSS={_rss_mb()} MB)", flush=True)

    # Step 2: Past entity features (strictly < t)
    t = time.perf_counter()
    num_nodes = int(max(tx_df["from_node_id"].max(), tx_df["to_node_id"].max())) + 1
    feat_df, amt_usd = compute_past_entity_features(
        tx_df,
        fx_converter=fx,
        cat_vocabs=cat_vocabs,
        velocity_windows_sec=cfg.features.velocity_windows_sec,
        num_nodes=num_nodes,
    )
    timings["past_entity_features"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}
    print(f"[M2.5] Past entity features done: shape={feat_df.shape} in {timings['past_entity_features']['sec']}s (RSS={_rss_mb()} MB)", flush=True)

    y_all = tx_df["is_laundering"].to_numpy(dtype=np.int8)
    X_train, y_train = feat_df.loc[train_mask], y_all[train_mask]
    X_val, y_val = feat_df.loc[val_mask], y_all[val_mask]
    X_test, y_test = feat_df.loc[test_mask], y_all[test_mask]

    # Step 3: XGBoost temporal OOF + main model
    t = time.perf_counter()
    print(f"[M2.5] Running 5-fold temporal OOF XGBoost inside Train ({len(X_train):,} rows)...", flush=True)
    oof_proba, oof_valid = generate_temporal_oof(
        X_train,
        y_train,
        n_splits=5,
        xgb_params={
            "n_estimators": 200,
            "max_depth": cfg.xgb.max_depth,
            "learning_rate": cfg.xgb.learning_rate,
        },
        seed=cfg.seed,
    )
    timings["xgb_oof"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}
    print(f"[M2.5] OOF done in {timings['xgb_oof']['sec']}s (valid={int(oof_valid.sum()):,}, pos={int(y_train[oof_valid].sum())}) (RSS={_rss_mb()} MB)", flush=True)

    t = time.perf_counter()
    print("[M2.5] Training main XGBoost (early stopping on Val)...", flush=True)
    xgb_model, xgb_meta = train_xgb_baseline(
        X_train,
        y_train,
        X_val,
        y_val,
        n_estimators=cfg.xgb.n_estimators,
        max_depth=cfg.xgb.max_depth,
        learning_rate=cfg.xgb.learning_rate,
        early_stopping_rounds=cfg.xgb.early_stopping_rounds,
        seed=cfg.seed,
        use_gpu=False,
    )
    xgb_model.save_model(str(ART_DIR / "xgb_model.json"))
    p_val_raw = xgb_model.predict_proba(X_val)[:, 1]
    p_test_raw = xgb_model.predict_proba(X_test)[:, 1]
    timings["xgb_main"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}
    print(f"[M2.5] Main XGB done in {timings['xgb_main']['sec']}s (best_iter={xgb_meta['best_iteration']}, spw={xgb_meta['scale_pos_weight']}) (RSS={_rss_mb()} MB)", flush=True)

    # Step 4: Calibration
    t = time.perf_counter()
    cal_result = fit_and_select_calibrator(oof_proba, y_train, p_val_raw, y_val)
    joblib.dump(cal_result, ART_DIR / "calibrator.joblib")

    p_val_platt = cal_result.platt_model.predict_proba(safe_logit(p_val_raw).reshape(-1, 1))[:, 1]
    p_val_iso = np.clip(cal_result.isotonic_model.predict(p_val_raw), 0.0, 1.0)
    p_val_cal = cal_result.transform(p_val_raw)

    p_test_platt = cal_result.platt_model.predict_proba(safe_logit(p_test_raw).reshape(-1, 1))[:, 1]
    p_test_iso = np.clip(cal_result.isotonic_model.predict(p_test_raw), 0.0, 1.0)
    p_test_cal = cal_result.transform(p_test_raw)
    timings["calibration"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}

    def _build_pred_df(mask: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray) -> pd.DataFrame:
        sub = tx_df.loc[mask, ["tx_id", "tx_seq", "ts_epoch", "timestamp_str", "payment_format", "is_laundering"]].copy()
        sub["amount_paid_usd"] = amt_usd[mask]
        sub["p_raw"] = p_raw.astype(np.float64)
        sub["p_cal"] = p_cal.astype(np.float64)
        return sub.reset_index(drop=True)

    val_preds_df = _build_pred_df(val_mask, p_val_raw, p_val_cal)
    test_preds_df = _build_pred_df(test_mask, p_test_raw, p_test_cal)
    train_oof_df = _build_pred_df(train_mask, oof_proba, np.where(oof_valid, oof_proba, np.nan))
    train_oof_df.to_parquet(ART_DIR / "xgb_preds_train_oof.parquet", index=False)
    val_preds_df.to_parquet(ART_DIR / "xgb_preds_val.parquet", index=False)
    test_preds_df.to_parquet(ART_DIR / "xgb_preds_test.parquet", index=False)

    # Step 5: Metrics, Shortcut audit, Typology recall, & Triage
    t = time.perf_counter()
    test_days = pd.to_datetime(test_preds_df["ts_epoch"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    test_daily_pos = (
        pd.DataFrame({"day": test_days, "is_laundering": y_test})
        .groupby("day")["is_laundering"]
        .agg(n_rows="count", n_laundering="sum")
        .reset_index()
        .to_dict(orient="records")
    )

    val_metrics = compute_detection_metrics(y_val, p_val_cal, n_boot=200, seed=cfg.seed)
    test_metrics = compute_detection_metrics(y_test, p_test_cal, n_boot=200, seed=cfg.seed)
    non_ach_test = compute_non_ach_slice_metrics(test_preds_df, score_col="p_cal", n_boot=200, seed=cfg.seed)

    # Wire positive prediction audit
    wire_mask = test_preds_df["payment_format"].astype(str) == "Wire"
    wire_df = test_preds_df.loc[wire_mask]
    wire_audit = {
        "n_rows": int(len(wire_df)),
        "n_laundering": int(wire_df["is_laundering"].sum()),
        "pred_pos_at_0_5": int((wire_df["p_cal"] >= 0.5).sum()),
        "pred_pos_at_0_1": int((wire_df["p_cal"] >= 0.1).sum()),
        "max_p_cal": round(float(wire_df["p_cal"].max()), 6) if len(wire_df) else 0.0,
        "mean_p_cal": round(float(wire_df["p_cal"].mean()), 6) if len(wire_df) else 0.0,
    }

    daily_budgets = [50, 100, 200]
    triage_test = evaluate_all_triage_scenarios(
        test_preds_df,
        daily_budgets=daily_budgets,
        c_review_usd=cfg.triage.c_review_usd,
        score_col="p_cal",
    )

    # Check if extreme max amount dominates prob_x_amount at daily_k=100
    ranked_amt = select_daily_top_k(test_preds_df, daily_k=100, formula="prob_x_amount")
    top10_amt_alerts = (
        ranked_amt.loc[ranked_amt["is_alert"] == 1]
        .sort_values("priority_score", ascending=False)
        .head(10)[["tx_id", "timestamp_str", "payment_format", "amount_paid_usd", "p_cal", "priority_score", "is_laundering"]]
        .to_dict(orient="records")
    )

    typology_at_50 = _typology_recall_at_alerts(test_preds_df, labels_eval_df, daily_k=50)
    typology_at_100 = _typology_recall_at_alerts(test_preds_df, labels_eval_df, daily_k=100)
    typology_at_200 = _typology_recall_at_alerts(test_preds_df, labels_eval_df, daily_k=200)
    typology_at_05 = compute_typology_recall(test_preds_df, labels_eval_df, threshold=0.5, score_col="p_cal")

    errors_test = extract_top_error_tables(test_preds_df, score_col="p_cal", top_n=50)
    timings["evaluation_and_triage"] = {"sec": round(time.perf_counter() - t, 2), "rss_mb": _rss_mb()}
    timings["total"] = {"sec": round(time.perf_counter() - t0, 2), "rss_mb": _rss_mb()}

    summary: Dict[str, Any] = {
        "timings_and_rss": timings,
        "fx_rates_train_support": fx_support,
        "calibration_winner": cal_result.winner,
        "calibration_val": {
            "raw": _cal_summary("raw", y_val, p_val_raw),
            "platt": _cal_summary("platt", y_val, p_val_platt),
            "isotonic": _cal_summary("isotonic", y_val, p_val_iso),
        },
        "calibration_test": {
            "raw": _cal_summary("raw", y_test, p_test_raw),
            "platt": _cal_summary("platt", y_test, p_test_platt),
            "isotonic": _cal_summary("isotonic", y_test, p_test_iso),
        },
        "xgb_best_iteration": xgb_meta["best_iteration"],
        "xgb_scale_pos_weight": xgb_meta["scale_pos_weight"],
        "top_15_features_gain": xgb_meta["feature_importance"][:15],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_daily_pos": test_daily_pos,
        "test_non_ach_audit": non_ach_test,
        "test_wire_audit": wire_audit,
        "test_typology_recall_at_0_5": typology_at_05,
        "test_typology_recall_at_k50": typology_at_50,
        "test_typology_recall_at_k100": typology_at_100,
        "test_typology_recall_at_k200": typology_at_200,
        "triage_test": triage_test,
        "top10_prob_x_amount_alerts": top10_amt_alerts,
    }
    _write_json(REP_DIR / "summary.json", summary)
    _write_json(REP_DIR / "top_errors_test.json", errors_test)

    print(f"\n[M2.5] COMPLETE in {timings['total']['sec']}s | Final RSS={_rss_mb()} MB")
    print(f"[M2.5] Saved summary -> {REP_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()


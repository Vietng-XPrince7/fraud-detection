"""
Branch A Training Job: FX conversion (Train only) -> strictly causal past entity features
-> XGBoost baseline + temporal OOF -> Platt vs Isotonic calibration -> Priority Triage
-> 8-typology Recall & non-ACH slice audit -> W&B logging.

Local smoke test:
    python -m modal_jobs.train_xgb --smoke-test --config configs/smoke_test.yaml

Modal T4 GPU job:
    modal run modal_jobs/train_xgb.py --config configs/v2_aml.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.temporal_split import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL
from src.evaluation.metrics import (
    compute_detection_metrics,
    compute_non_ach_slice_metrics,
    compute_typology_recall,
    extract_top_error_tables,
)
from src.features.fx_converter import FXConverter
from src.features.past_entity_features import compute_past_entity_features, fit_categorical_vocabs
from src.models.calibrate_fusion import fit_and_select_calibrator
from src.models.xgb_baseline import generate_temporal_oof, train_xgb_baseline
from src.triage.capacity_eval import evaluate_all_triage_scenarios
from src.utils.wandb_logger import SafeWandbLogger

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_xgb_pipeline(
    config_path: str | Path,
    data_dir_override: str | Path | None = None,
    out_dir_override: str | Path | None = None,
    use_gpu: bool = False,
) -> Dict[str, Any]:
    """Run complete Branch A (XGBoost + Calibration + Triage) pipeline."""
    t0 = time.perf_counter()
    cfg = load_config(config_path)

    data_dir = Path(data_dir_override) if data_dir_override else Path(cfg.data.output_dir)
    out_dir = Path(out_dir_override) if out_dir_override else (data_dir / "xgb")
    out_dir.mkdir(parents=True, exist_ok=True)

    tx_df = pd.read_parquet(data_dir / "transactions.parquet")
    tx_df = tx_df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    labels_eval_path = data_dir / "pattern_labels_eval.parquet"
    labels_eval_df = pd.read_parquet(labels_eval_path) if labels_eval_path.exists() else pd.DataFrame()

    train_mask = (tx_df["split"] == SPLIT_TRAIN).to_numpy()
    val_mask = (tx_df["split"] == SPLIT_VAL).to_numpy()
    test_mask = (tx_df["split"] == SPLIT_TEST).to_numpy()
    train_df = tx_df.loc[train_mask]

    # 1) Fit FX rates & categorical vocabs STRICTLY on Train
    fx = FXConverter(base_currency=cfg.features.base_currency).fit(train_df)
    fx.save(out_dir / "fx_rates_train.json")
    cat_vocabs = fit_categorical_vocabs(train_df)
    _write_json(out_dir / "cat_vocabs_train.json", cat_vocabs)

    # 2) Compute strictly causal past entity features in one chronological pass
    num_nodes = int(max(tx_df["from_node_id"].max(), tx_df["to_node_id"].max())) + 1
    feat_df, amt_usd = compute_past_entity_features(
        tx_df,
        fx_converter=fx,
        cat_vocabs=cat_vocabs,
        velocity_windows_sec=cfg.features.velocity_windows_sec,
        num_nodes=num_nodes,
    )

    y_all = tx_df["is_laundering"].to_numpy(dtype=np.int8)
    X_train, y_train = feat_df.loc[train_mask], y_all[train_mask]
    X_val, y_val = feat_df.loc[val_mask], y_all[val_mask]
    X_test, y_test = feat_df.loc[test_mask], y_all[test_mask]

    # 3) Temporal expanding-window OOF strictly inside Train
    oof_proba, oof_valid = generate_temporal_oof(
        X_train,
        y_train,
        n_splits=cfg.xgb.oof_n_splits,
        xgb_params={
            "n_estimators": min(cfg.xgb.n_estimators, 200),
            "max_depth": cfg.xgb.max_depth,
            "learning_rate": cfg.xgb.learning_rate,
        },
        seed=cfg.seed,
    )

    # 4) Main XGBoost model with early stopping on Val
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
        use_gpu=use_gpu,
    )
    xgb_model.save_model(str(out_dir / "xgb_model.json"))

    p_val_raw = xgb_model.predict_proba(X_val)[:, 1]
    p_test_raw = xgb_model.predict_proba(X_test)[:, 1]

    # 5) Calibration (Platt vs Isotonic) fitted on temporal OOF, selected on Val
    cal_result = fit_and_select_calibrator(oof_proba, y_train, p_val_raw, y_val)
    joblib.dump(cal_result, out_dir / "calibrator.joblib")
    p_val_cal = cal_result.transform(p_val_raw)
    p_test_cal = cal_result.transform(p_test_raw)

    # 6) Save predictions for downstream Mốc 3 Fusion & Mốc 5 Console
    def _build_pred_df(mask: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray) -> pd.DataFrame:
        sub = tx_df.loc[mask, ["tx_id", "tx_seq", "ts_epoch", "timestamp_str", "payment_format", "is_laundering"]].copy()
        sub["amount_paid_usd"] = amt_usd[mask]
        sub["p_raw"] = p_raw.astype(np.float64)
        sub["p_cal"] = p_cal.astype(np.float64)
        return sub.reset_index(drop=True)

    train_oof_df = _build_pred_df(train_mask, oof_proba, np.where(oof_valid, oof_proba, np.nan))
    val_preds_df = _build_pred_df(val_mask, p_val_raw, p_val_cal)
    test_preds_df = _build_pred_df(test_mask, p_test_raw, p_test_cal)

    train_oof_df.to_parquet(out_dir / "xgb_preds_train_oof.parquet", index=False)
    val_preds_df.to_parquet(out_dir / "xgb_preds_val.parquet", index=False)
    test_preds_df.to_parquet(out_dir / "xgb_preds_test.parquet", index=False)

    # 7) Detection metrics, 8-typology Recall, non-ACH shortcut audit, & Top-50 errors
    val_metrics = compute_detection_metrics(y_val, p_val_cal, n_boot=100, seed=cfg.seed)
    test_metrics = compute_detection_metrics(y_test, p_test_cal, n_boot=200, seed=cfg.seed)
    non_ach_test = compute_non_ach_slice_metrics(test_preds_df, score_col="p_cal", n_boot=100, seed=cfg.seed)

    # Use default threshold 0.5 for raw typology recall snapshot (triage top-k is evaluated separately)
    typology_test = (
        compute_typology_recall(
            test_preds_df,
            labels_eval_df,
            threshold=0.5,
            score_col="p_cal",
            typologies=cfg.data.typologies,
            unpatterned_label=cfg.data.unpatterned_label,
        )
        if len(labels_eval_df)
        else {}
    )
    errors_test = extract_top_error_tables(test_preds_df, score_col="p_cal", top_n=50)

    # 8) Priority Triage evaluation across 3 formulas & daily budgets
    triage_val = evaluate_all_triage_scenarios(
        val_preds_df,
        daily_budgets=cfg.triage.daily_budgets,
        c_review_usd=cfg.triage.c_review_usd,
        score_col="p_cal",
    )
    triage_test = evaluate_all_triage_scenarios(
        test_preds_df,
        daily_budgets=cfg.triage.daily_budgets,
        c_review_usd=cfg.triage.c_review_usd,
        score_col="p_cal",
    )

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "run_name": cfg.run_name,
        "elapsed_sec": elapsed,
        "fx_rates_count": len(fx.rates_to_usd_),
        "fx_fallback_currencies": fx.fallback_currencies_,
        "xgb_meta": xgb_meta,
        "calibration": cal_result.report,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_non_ach_audit": non_ach_test,
        "test_typology_recall_at_0_5": typology_test,
        "triage_val": triage_val,
        "triage_test": triage_test,
    }
    _write_json(out_dir / "xgb_report.json", report)
    _write_json(out_dir / "xgb_top_errors_test.json", errors_test)

    # 9) Safe W&B logging (no raw datasets uploaded)
    wb = SafeWandbLogger(
        enabled=cfg.wandb.enabled,
        project=cfg.wandb.project,
        run_name=f"{cfg.run_name}_xgb",
        mode=cfg.wandb.mode,
        config={"xgb": cfg.xgb.model_dump(), "triage": cfg.triage.model_dump()},
    )
    wb.log_metrics({
        "xgb/val_pr_auc": val_metrics["pr_auc"],
        "xgb/test_pr_auc": test_metrics["pr_auc"],
        "xgb/test_roc_auc": test_metrics["roc_auc"],
        "xgb/calibrator_winner": 1 if cal_result.winner == "platt" else 0,
        "xgb/test_non_ach_pr_auc": non_ach_test["non_ach_slice"]["pr_auc"],
    })
    wb.log_table("xgb/top_fn_test", errors_test["top_fn"])
    wb.log_table("xgb/top_fp_test", errors_test["top_fp"])
    wb.log_table("xgb/triage_test", [{k: v for k, v in r.items() if k != "assumed_fn_penalty_sensitivity"} for r in triage_test])
    wb.finish()

    return report


def _run_modal_job(config_path: str) -> Dict[str, Any]:
    from modal_jobs.common import VOLUME_MOUNT, get_base_image, get_secret, get_volume, require_modal

    modal = require_modal()
    cfg = load_config(config_path)
    app = modal.App("aml-v2-train-xgb")
    vol = get_volume(cfg.modal.volume_name)
    image = get_base_image().pip_install("xgboost>=2.0", "wandb")

    @app.function(
        image=image,
        gpu="T4",
        volumes={VOLUME_MOUNT: vol},
        secrets=[get_secret(cfg.modal.secret_name)],
        timeout=cfg.modal.xgb_timeout_sec,
    )
    def train_remote(cfg_path: str) -> Dict[str, Any]:
        import sys
        sys.path.insert(0, "/root")
        vol_root = Path(VOLUME_MOUNT)
        res = run_xgb_pipeline(
            config_path=f"/root/{cfg_path}",
            data_dir_override=vol_root / "processed",
            out_dir_override=vol_root / "artifacts" / "xgb",
            use_gpu=True,
        )
        vol.commit()
        return res

    with app.run():
        return train_remote.remote(config_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train Branch A XGBoost baseline + Calibration + Triage.")
    parser.add_argument("--config", default="configs/smoke_test.yaml", help="YAML config path")
    parser.add_argument("--smoke-test", action="store_true", help="Run locally without Modal")
    parser.add_argument("--data-dir", default=None, help="Optional processed data dir override")
    parser.add_argument("--out", default=None, help="Optional output dir override")
    args = parser.parse_args()

    if args.smoke_test:
        report = run_xgb_pipeline(
            config_path=args.config,
            data_dir_override=args.data_dir,
            out_dir_override=args.out,
            use_gpu=False,
        )
        print(f"[train_xgb] Smoke complete in {report['elapsed_sec']}s")
        print(f"  Calibrator winner: {report['calibration']['winner']} | "
              f"Brier raw={report['calibration']['val_metrics']['raw']['brier_score']} "
              f"platt={report['calibration']['val_metrics']['platt']['brier_score']} "
              f"iso={report['calibration']['val_metrics']['isotonic']['brier_score']}")
        print(f"  Val metrics:  {report['val_metrics']}")
        print(f"  Test metrics: {report['test_metrics']}")
        print(f"  non-ACH Test PR-AUC: {report['test_non_ach_audit']['non_ach_slice']['pr_auc']} "
              f"(ACH: {report['test_non_ach_audit']['ach_slice']['pr_auc']})")
        print(f"  Top-5 features (gain): {report['xgb_meta']['feature_importance'][:5]}")
        print(f"  Triage Test (first 3): {report['triage_test'][:3]}")
    else:
        report = _run_modal_job(args.config)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


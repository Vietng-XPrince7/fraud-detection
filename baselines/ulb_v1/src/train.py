"""
Training pipeline cho Fraud Detection.

Chạy thử với sample: python src/train.py --sample
Chạy với data thật:   python src/train.py
Ablation time feat.:  python src/train.py --no-time-features

Split THEO THỜI GIAN: train 60% | validation 20% | test 20% (xem data.time_split).
- train.py KHÔNG đụng vào test: validation dùng cho early stopping (và evaluate.py dùng
  validation để chọn threshold). Test chỉ được dùng trong evaluate.py.

Output (models/): builder.joblib, xgb_model.joblib, lr_model.joblib, meta.json
"""

import argparse
import json
import os

import joblib
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import TimeSeriesSplit

from data import load_data, time_split, split_xy
from features import FraudFeatureBuilder

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models")
SEED = 42

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    random_state=SEED,
)


def scale_pos_weight(y) -> float:
    pos = int((y == 1).sum())
    return float((y == 0).sum() / pos) if pos > 0 else 1.0


def time_series_cv(X_raw, y, use_time_features: bool, n_splits: int = 5):
    """
    CV theo thời gian (expanding window). Mỗi fold FIT LẠI feature builder trên phần train
    của fold đó -> không leak thống kê từ phần validation của fold.
    """
    scores = []
    for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X_raw), start=1):
        X_tr, X_va = X_raw.iloc[tr], X_raw.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        if y_tr.sum() == 0 or y_va.sum() == 0:
            print(f"  fold {i}: bỏ qua (thiếu fraud trong train hoặc validation của fold)")
            continue
        builder = FraudFeatureBuilder(use_time_features=use_time_features).fit(X_tr, y_tr)
        model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight(y_tr), n_jobs=-1)
        model.fit(builder.transform(X_tr), y_tr)
        proba = model.predict_proba(builder.transform(X_va))[:, 1]
        scores.append(average_precision_score(y_va, proba))
        print(f"  fold {i}: PR-AUC = {scores[-1]:.4f}")
    return np.array(scores)


def main(use_sample: bool = False, use_time_features: bool = True, skip_cv: bool = False):
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"[train] Loading data (sample={use_sample})...")
    df = load_data(use_sample=use_sample)
    train_df, val_df, test_df = time_split(df)
    X_train_raw, y_train = split_xy(train_df)
    X_val_raw, y_val = split_xy(val_df)

    print(f"[train] Rows  train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    print(f"[train] Fraud rate train: {y_train.mean():.4%} | val: {y_val.mean():.4%} "
          f"| test: {test_df['Class'].mean():.4%}")
    if y_val.sum() == 0:
        raise ValueError("Validation set không có fraud nào - cần data lớn hơn (hoặc dùng data thật).")

    # --- Features: fit CHỈ trên train ---
    builder = FraudFeatureBuilder(use_time_features=use_time_features).fit(X_train_raw, y_train)
    X_train = builder.transform(X_train_raw)
    X_val = builder.transform(X_val_raw)
    print(f"[train] Peak hours (từ train): {builder.peak_hours_} | "
          f"interaction cols (từ train): {builder.interaction_cols_}")

    # --- Baseline: Logistic Regression ---
    print("\n[train] === Baseline: Logistic Regression (báo cáo trên validation) ===")
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED, C=0.01)
    lr.fit(X_train, y_train)
    print(classification_report(y_val, lr.predict(X_val), target_names=["Normal", "Fraud"], zero_division=0))

    # --- Main model: XGBoost, early stopping trên validation ---
    print("\n[train] === Main model: XGBoost (báo cáo trên validation) ===")
    xgb_model = xgb.XGBClassifier(
        **XGB_PARAMS,
        scale_pos_weight=scale_pos_weight(y_train),
        early_stopping_rounds=30,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    print(f"[train] Best iteration: {xgb_model.best_iteration}")
    y_proba_val = xgb_model.predict_proba(X_val)[:, 1]
    print(classification_report(y_val, (y_proba_val >= 0.5).astype(int),
                                target_names=["Normal", "Fraud"], zero_division=0))
    print(f"[train] Validation PR-AUC (XGB): {average_precision_score(y_val, y_proba_val):.4f}")

    # --- Time-series CV (chỉ trên train) ---
    if not skip_cv:
        print("\n[train] === 5-Fold TimeSeriesSplit CV (PR-AUC, chỉ trên train) ===")
        cv_scores = time_series_cv(X_train_raw, y_train, use_time_features)
        if len(cv_scores):
            print(f"PR-AUC mean ± std: {cv_scores.mean():.4f} ± {cv_scores.std():.4f} "
                  f"({len(cv_scores)} folds)")

    # --- Save artifacts ---
    joblib.dump(builder, os.path.join(MODEL_DIR, "builder.joblib"))
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgb_model.joblib"))
    joblib.dump(lr, os.path.join(MODEL_DIR, "lr_model.joblib"))
    meta = {
        "use_sample": use_sample,
        "use_time_features": use_time_features,
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "feature_cols": builder.feature_cols_,
        "peak_hours": builder.peak_hours_,
        "interaction_cols": builder.interaction_cols_,
        "xgb_best_iteration": int(xgb_model.best_iteration),
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[train] Saved builder + models + meta to {MODEL_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true",
                        help="Dùng data/raw/creditcard_sample.csv để test nhanh pipeline")
    parser.add_argument("--no-time-features", action="store_true",
                        help="Bỏ hour/is_night/peak_hour/... (ablation)")
    parser.add_argument("--skip-cv", action="store_true", help="Bỏ qua CV cho nhanh")
    args = parser.parse_args()
    main(use_sample=args.sample, use_time_features=not args.no_time_features, skip_cv=args.skip_cv)

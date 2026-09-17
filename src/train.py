"""
Training pipeline cho Fraud Detection.

Chạy thử với sample: python src/train.py --sample
Chạy với data thật:   python src/train.py
Output: models/xgb_model.joblib, models/scaler.joblib, models/feature_cols.joblib
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, average_precision_score, classification_report

from features import build_features, scale_features, SCALE_COLS

MODEL_DIR = "models"
DATA_PATH = "data/raw/creditcard.csv"
SAMPLE_PATH = "data/raw/creditcard_sample.csv"


def load_data(use_sample: bool = False) -> pd.DataFrame:
    """Đọc dữ liệu từ file sample hoặc file dữ liệu thật dựa trên cờ use_sample."""
    path = SAMPLE_PATH if use_sample else DATA_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"[train] Khong tim thấy file du lieu tai: {path}")

    df = pd.read_csv(path)
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        print(f"[train] Dropping {n_dup} duplicate rows")
        df = df.drop_duplicates()
    return df


def main(use_sample: bool = False):
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"[train] Loading data (sample={use_sample})...")
    df = load_data(use_sample=use_sample)
    df = build_features(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]
    feature_cols = list(X.columns)

    print(f"[train] Fraud rate overall: {y.mean():.4%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[train] Train fraud rate: {y_train.mean():.4%} | Test fraud rate: {y_test.mean():.4%}")

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, SCALE_COLS)

    # --- Baseline: Logistic Regression ---
    print("\n[train] === Baseline: Logistic Regression ===")
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42, C=0.01)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    print(classification_report(y_test, y_pred_lr, target_names=["Normal", "Fraud"]))

    # --- Main model: XGBoost ---
    print("\n[train] === Main model: XGBoost ===")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if (y_train == 1).sum() > 0 else 1.0

    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
    )
    xgb_model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=50,
    )

    y_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
    y_pred_xgb = (y_proba_xgb >= 0.5).astype(int)
    print(classification_report(y_test, y_pred_xgb, target_names=["Normal", "Fraud"]))

    # --- Cross-validation (PR-AUC, Stratified K-Fold) ---
    print("\n[train] === 5-Fold CV (PR-AUC) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pr_auc_scorer = make_scorer(average_precision_score, response_method="predict_proba")
    cv_scores = cross_val_score(
        xgb_model, X_train_scaled, y_train, cv=skf, scoring=pr_auc_scorer, n_jobs=-1
    )
    print(f"PR-AUC per fold: {np.round(cv_scores, 4)}")
    print(f"PR-AUC mean ± std: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # --- Save artifacts ---
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgb_model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.joblib"))
    X_test_scaled.to_csv(os.path.join(MODEL_DIR, "X_test_scaled.csv"), index=False)
    y_test.to_csv(os.path.join(MODEL_DIR, "y_test.csv"), index=False)
    print(f"\n[train] Saved model + scaler + feature_cols to {MODEL_DIR}/")


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument(
        "--sample", action="store_true", help="Dùng data/raw/creditcard_sample.csv để test nhanh pipeline"
    )
    args = parse.parse_args()
    main(use_sample=args.sample)
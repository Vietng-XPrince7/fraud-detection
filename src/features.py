"""
Feature engineering cho Fraud Detection.

Nguyên tắc quan trọng nhất trong file này:
- KHÔNG fit bất kỳ scaler/statistic nào trên toàn bộ dataset.
- Mọi thứ "học" từ data (mean, std, scaler) phải fit trên train,
  rồi transform sang test. Nếu không -> data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# Các cột sẽ được scale sau khi engineer xong
SCALE_COLS = ["log_amount", "amount_zscore", "hour", "day_number"] + [
    f"V{i}" for i in range(1, 29)
]


def engineer_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"])
    df["amount_bin"] = pd.qcut(df["Amount"], q=10, labels=False, duplicates="drop")

    global_mean = df["Amount"].mean()
    global_std = df["Amount"].std()
    df["amount_zscore"] = (df["Amount"] - global_mean) / global_std

    df["is_small_amount"] = (df["Amount"] < 10).astype(int)
    df["is_large_amount"] = (df["Amount"] > df["Amount"].quantile(0.95)).astype(int)
    return df


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = (df["Time"] // 3600) % 24
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    df["is_business_hours"] = df["hour"].apply(lambda h: 1 if 9 <= h <= 17 else 0)
    df["day_number"] = (df["Time"] // 86400).astype(int)
    return df


def engineer_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["high_amount_night"] = df["is_large_amount"] * df["is_night"]
    df["small_amount_offhours"] = df["is_small_amount"] * (1 - df["is_business_hours"])
    # V14, V12, V10 thường có separation tốt nhất fraud vs normal (xác nhận lại ở bước EDA)
    df["amount_v14"] = df["log_amount"] * df["V14"]
    df["amount_v12"] = df["log_amount"] * df["V12"]
    df["amount_v10"] = df["log_amount"] * df["V10"]
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline đầy đủ: raw df (có Time, Amount, V1..V28[, Class]) -> feature df."""
    df = engineer_amount_features(df)
    df = engineer_time_features(df)
    df = engineer_interaction_features(df)
    df = df.drop(columns=["Time", "Amount"])
    return df


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, cols_to_scale=SCALE_COLS):
    """Fit RobustScaler trên train, transform cả train và test."""
    scaler = RobustScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    return X_train_scaled, X_test_scaled, scaler

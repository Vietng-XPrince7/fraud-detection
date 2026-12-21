"""
Feature engineering cho Fraud Detection.

Nguyên tắc: MỌI thứ "học" từ data (mean/std, quantile, bin edges, peak hours,
top-k feature tương tác, scaler) chỉ được học trong fit() trên TRAIN,
lưu vào object, rồi transform() dùng lại. Nhờ vậy:
  1. Không leakage sang val/test.
  2. transform() chạy đúng cho 1 giao dịch đơn lẻ (predict.py) - trước đây
     std/qcut/quantile tính trên 1 dòng nên inference sai hoặc crash.
  3. Chỉ cần lưu 1 file (builder.joblib) thay vì scaler + feature_cols + peak_hours.

Lưu ý về cột Time của dataset Kaggle: là số giây kể từ giao dịch ĐẦU TIÊN trong ~2 ngày,
không phải giờ trong ngày thật. Các feature hour/is_night/... chỉ là proxy;
dùng use_time_features=False để làm ablation xem chúng có thật sự giúp không.
`day_number` đã bị bỏ: nó chỉ là proxy tăng đơn điệu theo thời gian, không tổng quát hoá
được sang tương lai khi split theo thời gian.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", "Amount"] + V_COLS


class FraudFeatureBuilder:
    """Sklearn-style: fit(X_raw, y) trên train -> transform(X_raw) ở mọi nơi."""

    def __init__(self, top_k_interactions: int = 3, top_n_peak_hours: int = 2,
                 use_time_features: bool = True):
        self.top_k_interactions = top_k_interactions
        self.top_n_peak_hours = top_n_peak_hours
        self.use_time_features = use_time_features

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y) -> "FraudFeatureBuilder":
        self._check_input(X)
        y = pd.Series(np.asarray(y), index=X.index)
        fraud = y == 1
        if fraud.sum() == 0 or (~fraud).sum() == 0:
            raise ValueError("Train set cần có cả 2 lớp (fraud và normal) để fit features.")

        # Thống kê Amount - chỉ từ train
        amount = X["Amount"]
        self.amount_mean_ = float(amount.mean())
        self.amount_std_ = float(amount.std()) or 1.0
        self.amount_q95_ = float(amount.quantile(0.95))
        _, bins = pd.qcut(amount, q=10, retbins=True, duplicates="drop")
        bins = np.asarray(bins, dtype=float)
        bins[0], bins[-1] = -np.inf, np.inf  # giá trị ngoài khoảng train vẫn rơi vào bin đầu/cuối
        self.amount_bins_ = bins

        # Peak hours của fraud - chỉ từ train
        self.peak_hours_ = []
        if self.use_time_features:
            hour = self._hour(X["Time"])
            fraud_hours = hour[fraud.values].value_counts(normalize=True)
            self.peak_hours_ = [int(h) for h in fraud_hours.head(self.top_n_peak_hours).index]

        # Top-k V-feature theo separation |mean_fraud - mean_normal| / std - chỉ từ train
        # (trước đây hard-code V17/V14/V12 chọn từ EDA trên toàn dataset = leakage nhẹ)
        mu_fraud = X.loc[fraud, V_COLS].mean()
        mu_normal = X.loc[~fraud, V_COLS].mean()
        std = X[V_COLS].std().replace(0, np.nan)
        separation = ((mu_fraud - mu_normal).abs() / std).fillna(0.0)
        self.interaction_cols_ = separation.sort_values(ascending=False) \
            .head(self.top_k_interactions).index.tolist()
        self.separation_ = separation.to_dict()

        # Scaler - fit trên train đã engineer
        feats = self._engineer(X)
        self.scale_cols_ = ["log_amount", "amount_zscore"] \
            + (["hour"] if self.use_time_features else []) + V_COLS
        self.scaler_ = RobustScaler().fit(feats[self.scale_cols_])
        self.feature_cols_ = list(feats.columns)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_input(X)
        out = self._engineer(X)
        out[self.scale_cols_] = self.scaler_.transform(out[self.scale_cols_])
        return out[self.feature_cols_]

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------- internals
    @staticmethod
    def _hour(time: pd.Series) -> pd.Series:
        return ((time // 3600) % 24).astype(int)

    @staticmethod
    def _check_input(X: pd.DataFrame) -> None:
        missing = [c for c in RAW_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"Thiếu cột đầu vào: {missing}")
        if X[["Time", "Amount"]].isna().any().any():
            raise ValueError("Time/Amount không được NaN")

    def _engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        """Chỉ dùng thống kê đã học (self.*_) - không nhìn vào phân phối của X."""
        raw = X[RAW_COLS]
        amount = raw["Amount"]
        out = raw.drop(columns=["Time", "Amount"]).astype(float)

        out["log_amount"] = np.log1p(amount.clip(lower=0))
        out["amount_bin"] = pd.cut(amount, self.amount_bins_, labels=False).astype(int)
        out["amount_zscore"] = (amount - self.amount_mean_) / self.amount_std_
        out["is_small_amount"] = (amount < 10).astype(int)
        out["is_large_amount"] = (amount > self.amount_q95_).astype(int)

        for c in self.interaction_cols_:
            out[f"amount_{c.lower()}"] = out["log_amount"] * out[c]

        if self.use_time_features:
            hour = self._hour(raw["Time"])
            is_night = ((hour < 6) | (hour >= 22)).astype(int)
            is_business = ((hour >= 9) & (hour <= 17)).astype(int)
            out["hour"] = hour.astype(float)
            out["is_night"] = is_night
            out["is_business_hours"] = is_business
            out["is_fraud_peak_hour"] = hour.isin(self.peak_hours_).astype(int)
            out["high_amount_night"] = out["is_large_amount"] * is_night
            out["small_amount_offhours"] = out["is_small_amount"] * (1 - is_business)
        return out

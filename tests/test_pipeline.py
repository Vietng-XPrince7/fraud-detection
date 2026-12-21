"""
Chạy: pytest tests/ -q   (từ thư mục gốc repo)
Dùng data giả lập có cấu trúc giống creditcard.csv nên không cần tải dataset.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import time_split, split_xy  # noqa: E402
from features import FraudFeatureBuilder, V_COLS  # noqa: E402


def make_synthetic(n=6000, fraud_rate=0.02, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Time": np.sort(rng.uniform(0, 172_800, n)).round(0)})
    df["Amount"] = rng.lognormal(3.0, 1.3, n).round(2)
    for c in V_COLS:
        df[c] = rng.normal(0, 1, n)
    fraud = rng.random(n) < fraud_rate
    df["Class"] = fraud.astype(int)
    df.loc[fraud, "V14"] -= 3.0   # tín hiệu fraud giống dataset thật
    df.loc[fraud, "V17"] -= 2.0
    df.loc[fraud, "V12"] -= 2.0
    return df


@pytest.fixture(scope="module")
def splits():
    return time_split(make_synthetic())


def test_time_split_is_chronological_and_disjoint(splits):
    train, val, test = splits
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()
    assert len(train) + len(val) + len(test) == 6000


def test_fit_uses_only_train_statistics(splits):
    train, val, _ = splits
    X_tr, y_tr = split_xy(train)
    b = FraudFeatureBuilder().fit(X_tr, y_tr)
    assert b.amount_mean_ == pytest.approx(X_tr["Amount"].mean())
    assert b.amount_q95_ == pytest.approx(X_tr["Amount"].quantile(0.95))
    # transform val/test không được làm đổi thống kê đã học
    before = (b.amount_mean_, b.amount_std_, b.amount_q95_, list(b.peak_hours_))
    b.transform(split_xy(val)[0])
    assert before == (b.amount_mean_, b.amount_std_, b.amount_q95_, list(b.peak_hours_))


def test_single_row_matches_batch(splits):
    """Train/serve consistency: transform 1 dòng == dòng tương ứng khi transform cả batch."""
    train, _, test = splits
    b = FraudFeatureBuilder().fit(*split_xy(train))
    X_test, _ = split_xy(test)
    batch = b.transform(X_test)
    for i in (0, 10, 100):
        single = b.transform(X_test.iloc[[i]])
        np.testing.assert_allclose(single.values, batch.iloc[[i]].values, rtol=1e-9, atol=1e-9)


def test_feature_columns_stable_and_no_label(splits):
    train, _, test = splits
    b = FraudFeatureBuilder().fit(*split_xy(train))
    out = b.transform(split_xy(test)[0])
    assert list(out.columns) == b.feature_cols_
    assert "Class" not in out.columns and "Time" not in out.columns and "Amount" not in out.columns
    assert not out.isna().any().any()


def test_no_time_features_ablation(splits):
    train, _, test = splits
    b = FraudFeatureBuilder(use_time_features=False).fit(*split_xy(train))
    out = b.transform(split_xy(test)[0])
    assert not {"hour", "is_night", "is_fraud_peak_hour"} & set(out.columns)


def test_missing_column_raises(splits):
    train, _, _ = splits
    b = FraudFeatureBuilder().fit(*split_xy(train))
    with pytest.raises(ValueError):
        b.transform(pd.DataFrame([{"Time": 1.0, "Amount": 5.0}]))

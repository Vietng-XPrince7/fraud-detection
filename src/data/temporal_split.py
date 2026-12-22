"""
Strict chronological 60/20/20 temporal split snapped to timestamp boundaries.

Guarantees ZERO timestamp overlap and strict tx_seq ordering across splits:
    max(train.ts_epoch) < min(val.ts_epoch)  and  max(val.ts_epoch) < min(test.ts_epoch)
    max(train.tx_seq)   < min(val.tx_seq)    and  max(val.tx_seq)   < min(test.tx_seq)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2
SPLIT_NAMES = {SPLIT_TRAIN: "train", SPLIT_VAL: "val", SPLIT_TEST: "test"}


def _snap_to_ts_boundary(ts_values: np.ndarray, target_idx: int, min_idx: int, max_idx: int) -> int:
    """
    Snap a candidate split index to the nearest timestamp change boundary so that
    ts_values[idx - 1] < ts_values[idx].
    """
    n = len(ts_values)
    target_idx = max(min_idx, min(max_idx, target_idx))
    if 0 < target_idx < n and ts_values[target_idx - 1] < ts_values[target_idx]:
        return target_idx

    # Search outward (right and left) for the closest strict timestamp boundary
    left = target_idx - 1
    while left > min_idx and ts_values[left - 1] == ts_values[left]:
        left -= 1
    right = target_idx + 1
    while right < max_idx and ts_values[right - 1] == ts_values[right]:
        right += 1

    left_valid = min_idx <= left < max_idx and ts_values[left - 1] < ts_values[left]
    right_valid = min_idx <= right < max_idx and ts_values[right - 1] < ts_values[right]

    if left_valid and right_valid:
        return left if (target_idx - left) <= (right - target_idx) else right
    if left_valid:
        return left
    if right_valid:
        return right
    raise ValueError(
        "Unable to find a strict non-overlapping timestamp boundary for temporal split. "
        "Ensure data spans at least 3 distinct timestamps."
    )


def assign_temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> pd.DataFrame:
    """
    Assign strict chronological split labels (0=train, 1=val, 2=test) without
    splitting any timestamp across boundaries.
    """
    if not (0.999 <= train_frac + val_frac + test_frac <= 1.001):
        raise ValueError("Split fractions must sum to 1.0.")
    if df["ts_epoch"].isna().any() or df["tx_seq"].isna().any():
        raise ValueError("ts_epoch and tx_seq must not contain NaN values.")

    out = df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    ts_vals = out["ts_epoch"].to_numpy()
    n = len(out)
    if n < 3 or len(np.unique(ts_vals)) < 3:
        raise ValueError("Dataset must contain at least 3 rows and 3 distinct timestamps.")

    raw_train_end = int(round(n * train_frac))
    raw_val_end = int(round(n * (train_frac + val_frac)))

    train_end = _snap_to_ts_boundary(ts_vals, raw_train_end, min_idx=1, max_idx=n - 2)
    val_end = _snap_to_ts_boundary(ts_vals, raw_val_end, min_idx=train_end + 1, max_idx=n - 1)

    split_arr = np.full(n, SPLIT_TEST, dtype=np.int8)
    split_arr[:train_end] = SPLIT_TRAIN
    split_arr[train_end:val_end] = SPLIT_VAL
    out["split"] = split_arr

    # Final defensive invariants
    tr = out.loc[out["split"] == SPLIT_TRAIN]
    va = out.loc[out["split"] == SPLIT_VAL]
    te = out.loc[out["split"] == SPLIT_TEST]
    assert tr["ts_epoch"].max() < va["ts_epoch"].min(), "Train/Val timestamp overlap detected!"
    assert va["ts_epoch"].max() < te["ts_epoch"].min(), "Val/Test timestamp overlap detected!"
    assert tr["tx_seq"].max() < va["tx_seq"].min(), "Train/Val tx_seq overlap detected!"
    assert va["tx_seq"].max() < te["tx_seq"].min(), "Val/Test tx_seq overlap detected!"
    return out


def _epoch_str(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def split_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return row count, laundering rate, timestamp and tx_seq ranges per split."""
    total_rows = len(df)
    summary: Dict[str, Any] = {"total_rows": int(total_rows), "splits": {}}
    for code, name in SPLIT_NAMES.items():
        sub = df.loc[df["split"] == code]
        n = int(len(sub))
        n_laund = int(sub["is_laundering"].sum()) if n > 0 else 0
        summary["splits"][name] = {
            "split_code": code,
            "n_rows": n,
            "fraction": round(n / total_rows, 6) if total_rows > 0 else 0.0,
            "n_laundering": n_laund,
            "laundering_rate": round(n_laund / n, 8) if n > 0 else 0.0,
            "min_ts": _epoch_str(int(sub["ts_epoch"].min())) if n > 0 else None,
            "max_ts": _epoch_str(int(sub["ts_epoch"].max())) if n > 0 else None,
            "min_tx_seq": int(sub["tx_seq"].min()) if n > 0 else None,
            "max_tx_seq": int(sub["tx_seq"].max()) if n > 0 else None,
        }
    return summary


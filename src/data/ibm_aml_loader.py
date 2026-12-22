"""
IBM AML (HI-Small_Trans.csv) loader, 10-day window filter, and causality helper.

Key guarantees:
1. Handles IBM AML's duplicate 'Account' column headers cleanly -> from_account / to_account.
2. Reads IDs as strings (keep_default_na=False) and shares canonical normalize_bank_id /
   normalize_account_id helpers with patterns_parser.py (prevents leading-zero mismatch
   between '021174' and '21174' and prevents hex IDs like '808939E80' turning into floats).
3. Keeps amount_received / amount_paid as float64 (NOT float32) so 9-12 digit amounts
   like 5738987.96 never suffer rounding drift before pattern matching or SAR grounding.
4. Logs & records out-of-window outlier statistics BOTH before main_window_start
   and after main_window_end (row counts, laundering counts, laundering rates).
5. Sorts deterministically by (ts_epoch, raw_row_idx) and assigns strictly monotonic
   tx_seq (0..N-1) and unique tx_id (0..N-1).
6. Provides filter_causal_edges() enforcing strict dual causality:
   edge.ts_epoch < target.ts_epoch AND edge.tx_seq < target.tx_seq.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import parse_utc_epoch

logger = logging.getLogger(__name__)

RAW_COLUMN_NAMES = [
    "timestamp_raw",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]

NORMALIZED_REQUIRED_COLS = set(RAW_COLUMN_NAMES)


def normalize_bank_id(val: Any) -> str:
    """Strip whitespace and leading zeros for numeric bank IDs ('021174' -> '21174', '000' -> '0')."""
    s = str(val).strip()
    if s.isdigit():
        return s.lstrip("0") or "0"
    return s.upper()


def normalize_account_id(val: Any) -> str:
    """Canonical uppercase string representation preserving hex characters (e.g. '808939E80')."""
    return str(val).strip().upper()


def _normalize_bank_series_fast(series: pd.Series) -> pd.Series:
    """Fast dictionary-mapped bank ID normalization (handles ~30K unique banks over 5M rows)."""
    uniques = series.astype(str).unique()
    mapping = {u: normalize_bank_id(u) for u in uniques}
    return series.astype(str).map(mapping)


def _normalize_account_series_fast(series: pd.Series) -> pd.Series:
    """Fast string account ID normalization without float/scientific-notation coercion."""
    return series.astype(str).str.strip().str.upper()


def _epoch_to_str(epoch: int | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _bucket_stats(df: pd.DataFrame) -> Dict[str, Any]:
    n_rows = int(len(df))
    n_laund = int(df["is_laundering"].sum()) if n_rows > 0 else 0
    rate = float(n_laund / n_rows) if n_rows > 0 else 0.0
    return {
        "n_rows": n_rows,
        "n_laundering": n_laund,
        "laundering_rate": round(rate, 8),
    }


def _normalize_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cols_clean = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols_clean

    raw_ibm_expected = [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
    ]
    if cols_clean == raw_ibm_expected:
        df.columns = RAW_COLUMN_NAMES
        return df

    if len(cols_clean) == 11 and cols_clean[0].lower() == "timestamp" and "is laundering" in cols_clean[-1].lower():
        df.columns = RAW_COLUMN_NAMES
        return df

    if NORMALIZED_REQUIRED_COLS.issubset(set(cols_clean)):
        return df

    raise ValueError(
        f"Unrecognized IBM AML CSV schema. Got columns: {cols_clean}. "
        f"Expected raw HI-Small header or {sorted(NORMALIZED_REQUIRED_COLS)}."
    )


def parse_timestamp_to_epoch(ts_series: pd.Series, ts_format: str = "%Y/%m/%d %H:%M") -> pd.Series:
    """Parse timestamps to UTC epoch seconds safely across pandas 2.x and 3.x."""
    dt = pd.to_datetime(ts_series, format=ts_format, utc=True, errors="coerce")
    if dt.isna().any():
        na_mask = dt.isna()
        dt.loc[na_mask] = pd.to_datetime(ts_series[na_mask], utc=True, errors="coerce")
    if dt.isna().any():
        bad_examples = ts_series[dt.isna()].head(5).tolist()
        raise ValueError(f"Failed to parse {int(dt.isna().sum())} timestamps. Examples: {bad_examples}")
    epoch_origin = pd.Timestamp("1970-01-01", tz="UTC")
    return ((dt - epoch_origin) // pd.Timedelta("1s")).astype("int64")


def build_node_vocab(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic node vocabulary (node_id 0..V-1) in first-appearance order."""
    from_nodes = df[["from_node", "from_bank"]].rename(
        columns={"from_node": "node_name", "from_bank": "bank_id"}
    )
    to_nodes = df[["to_node", "to_bank"]].rename(
        columns={"to_node": "node_name", "to_bank": "bank_id"}
    )
    vocab = pd.concat([from_nodes, to_nodes], ignore_index=True)
    vocab = vocab.drop_duplicates(subset=["node_name"], keep="first").reset_index(drop=True)
    vocab.insert(0, "node_id", np.arange(len(vocab), dtype=np.int32))
    vocab["node_name"] = vocab["node_name"].astype("string")
    vocab["bank_id"] = vocab["bank_id"].astype("string")
    return vocab


def load_ibm_aml(
    trans_csv: str | Path,
    main_window_start: str = "2022-09-01 00:00:00",
    main_window_end: str = "2022-09-10 23:59:59",
    timestamp_format: str = "%Y/%m/%d %H:%M",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load HI-Small_Trans.csv, filter out transactions outside the main 10-day window,
    sort deterministically, assign monotonic tx_seq & tx_id, and build node_vocab.

    Note:
        amount_received and amount_paid are preserved as float64 to avoid precision loss
        on 9-12 digit transaction amounts (e.g. 5738987.96).
    """
    csv_path = Path(trans_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"IBM AML transaction CSV not found: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={
            "Timestamp": str,
            "From Bank": str,
            "Account": str,
            "To Bank": str,
            "Account.1": str,
            "from_bank": str,
            "from_account": str,
            "to_bank": str,
            "to_account": str,
            "Amount Received": np.float64,
            "Amount Paid": np.float64,
            "Receiving Currency": str,
            "Payment Currency": str,
            "Payment Format": str,
            "Is Laundering": np.int8,
        },
        keep_default_na=False,
        low_memory=False,
    )
    df = _normalize_raw_dataframe(df)
    df["_raw_row_idx"] = np.arange(len(df), dtype=np.int64)

    df["ts_epoch"] = parse_timestamp_to_epoch(df["timestamp_raw"], ts_format=timestamp_format)
    df["is_laundering"] = pd.to_numeric(df["is_laundering"], errors="raise").astype("int8")

    # Compute detailed 10-day window filter stats BEFORE dropping outliers
    start_epoch = parse_utc_epoch(main_window_start)
    end_epoch = parse_utc_epoch(main_window_end)

    before_mask = df["ts_epoch"] < start_epoch
    after_mask = df["ts_epoch"] > end_epoch
    in_window_mask = (~before_mask) & (~after_mask)
    excluded_mask = before_mask | after_mask

    min_raw_ts = int(df["ts_epoch"].min()) if len(df) else None
    max_raw_ts = int(df["ts_epoch"].max()) if len(df) else None

    window_filter_stats: Dict[str, Any] = {
        "source_csv": str(csv_path),
        "main_window_start": main_window_start,
        "main_window_end": main_window_end,
        "main_window_start_epoch": start_epoch,
        "main_window_end_epoch": end_epoch,
        "min_raw_ts": _epoch_to_str(min_raw_ts),
        "max_raw_ts": _epoch_to_str(max_raw_ts),
        "total_raw": _bucket_stats(df),
        "before_window": _bucket_stats(df.loc[before_mask]),
        "after_window": _bucket_stats(df.loc[after_mask]),
        "excluded_total": _bucket_stats(df.loc[excluded_mask]),
        "retained": _bucket_stats(df.loc[in_window_mask]),
    }

    logger.info(
        "[ibm_aml_loader] Window [%s .. %s] | total=%d | retained=%d (laund=%d, %.4f%%) | "
        "before=%d (laund=%d, %.4f%%) | after=%d (laund=%d, %.4f%%)",
        main_window_start,
        main_window_end,
        window_filter_stats["total_raw"]["n_rows"],
        window_filter_stats["retained"]["n_rows"],
        window_filter_stats["retained"]["n_laundering"],
        window_filter_stats["retained"]["laundering_rate"] * 100,
        window_filter_stats["before_window"]["n_rows"],
        window_filter_stats["before_window"]["n_laundering"],
        window_filter_stats["before_window"]["laundering_rate"] * 100,
        window_filter_stats["after_window"]["n_rows"],
        window_filter_stats["after_window"]["n_laundering"],
        window_filter_stats["after_window"]["laundering_rate"] * 100,
    )

    df = df.loc[in_window_mask].copy()
    if len(df) == 0:
        raise ValueError(
            f"No transactions remain inside main window [{main_window_start} .. {main_window_end}]."
        )

    # Fast canonical normalization (shared with patterns_parser.py)
    df["from_bank"] = _normalize_bank_series_fast(df["from_bank"])
    df["to_bank"] = _normalize_bank_series_fast(df["to_bank"])
    df["from_account"] = _normalize_account_series_fast(df["from_account"])
    df["to_account"] = _normalize_account_series_fast(df["to_account"])
    df["from_node"] = (df["from_bank"] + "_" + df["from_account"]).astype("string")
    df["to_node"] = (df["to_bank"] + "_" + df["to_account"]).astype("string")

    df["receiving_currency"] = df["receiving_currency"].astype(str).str.strip()
    df["payment_currency"] = df["payment_currency"].astype(str).str.strip()
    df["payment_format"] = df["payment_format"].astype(str).str.strip()

    # Deterministic chronological sort -> monotonic tx_seq & unique tx_id
    df = df.sort_values(["ts_epoch", "_raw_row_idx"], kind="mergesort").reset_index(drop=True)
    df["tx_seq"] = np.arange(len(df), dtype=np.int64)
    df["tx_id"] = np.arange(len(df), dtype=np.int64)

    # Build node vocab and integer node indices
    node_vocab = build_node_vocab(df)
    node_to_id = dict(zip(node_vocab["node_name"].tolist(), node_vocab["node_id"].tolist()))
    df["from_node_id"] = df["from_node"].map(node_to_id).astype(np.int32)
    df["to_node_id"] = df["to_node"].map(node_to_id).astype(np.int32)

    # Keep amounts in float64 to preserve 9-12 digit precision (avoid float32 drift!)
    df["amount_received"] = pd.to_numeric(df["amount_received"], errors="raise").astype(np.float64)
    df["amount_paid"] = pd.to_numeric(df["amount_paid"], errors="raise").astype(np.float64)
    df["receiving_currency"] = df["receiving_currency"].astype("category")
    df["payment_currency"] = df["payment_currency"].astype("category")
    df["payment_format"] = df["payment_format"].astype("category")

    # Format timestamp_str via unique epoch lookup (14K unique minutes vs 5M rows)
    unique_eps = df["ts_epoch"].unique()
    ep_str_map = {int(ep): _epoch_to_str(int(ep)) for ep in unique_eps}
    df["timestamp_str"] = df["ts_epoch"].map(ep_str_map).astype("string")

    keep_cols = [
        "tx_id",
        "tx_seq",
        "ts_epoch",
        "timestamp_str",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "from_node",
        "to_node",
        "from_node_id",
        "to_node_id",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "payment_format",
        "is_laundering",
    ]
    return df[keep_cols], node_vocab, window_filter_stats


def filter_causal_edges(
    df: pd.DataFrame,
    target_ts_epoch: int,
    target_tx_seq: int,
) -> pd.DataFrame:
    """
    Enforce the STRICT dual causality lock on candidate context edges:
        edge.ts_epoch < target_ts_epoch AND edge.tx_seq < target_tx_seq

    Same-minute transactions (ts_epoch == target_ts_epoch) are excluded to avoid
    intra-minute ordering ambiguity and leakage.
    """
    mask = (df["ts_epoch"] < int(target_ts_epoch)) & (df["tx_seq"] < int(target_tx_seq))
    return df.loc[mask]

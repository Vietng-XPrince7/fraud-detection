"""
Mốc 1.5 — Comprehensive EDA & Integrity Check on real IBM AML HI-Small files.

Reads raw CSVs with dtype=str where appropriate so leading zeros and potential
scientific-notation strings (e.g. '8.09E+85') are never silently corrupted.

Usage:
    python scripts/eda_ibm_aml.py
Outputs:
    reports/v2/eda_ibm_aml.json
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

AML_DIR = Path("data/raw/aml")
TRANS_CSV = AML_DIR / "HI-Small_Trans.csv"
ACCOUNTS_CSV = AML_DIR / "HI-Small_accounts.csv"
PATTERNS_TXT = AML_DIR / "HI-Small_Patterns.txt"
OUT_JSON = Path("reports/v2/eda_ibm_aml.json")

WIN_START_STR = "2022-09-01 00:00:00"
WIN_END_STR = "2022-09-10 23:59:59"
SCI_RE = re.compile(r"^[0-9.]+[eE][+-]?[0-9]+$")
BEGIN_RE = re.compile(r"^\s*BEGIN\s+LAUNDERING\s+ATTEMPT\s*-\s*(.+?)\s*$", re.IGNORECASE)
END_RE = re.compile(r"^\s*END\s+LAUNDERING\s+ATTEMPT\b", re.IGNORECASE)


def _strip_zeros(s: str) -> str:
    s = s.strip()
    if s.isdigit():
        return s.lstrip("0") or "0"
    return s.upper()


def _parse_ts_epoch(ts_series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(ts_series, format="%Y/%m/%d %H:%M", utc=True, errors="coerce")
    if dt.isna().any():
        mask = dt.isna()
        dt.loc[mask] = pd.to_datetime(ts_series[mask], utc=True, errors="coerce")
    origin = pd.Timestamp("1970-01-01", tz="UTC")
    return ((dt - origin) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def _epoch_str(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _split_estimate(ts_epoch: np.ndarray, y: np.ndarray, name: str) -> Dict[str, Any]:
    order = np.argsort(ts_epoch, kind="mergesort")
    ts_s = ts_epoch[order]
    y_s = y[order]
    n = len(ts_s)

    def _snap(idx: int, lo: int, hi: int) -> int:
        idx = max(lo, min(hi, idx))
        if ts_s[idx - 1] < ts_s[idx]:
            return idx
        left = idx - 1
        while left > lo and ts_s[left - 1] == ts_s[left]:
            left -= 1
        right = idx + 1
        while right < hi and ts_s[right - 1] == ts_s[right]:
            right += 1
        if lo <= left < hi and ts_s[left - 1] < ts_s[left]:
            if lo <= right < hi and ts_s[right - 1] < ts_s[right]:
                return left if (idx - left) <= (right - idx) else right
            return left
        return right

    tr_end = _snap(int(round(n * 0.60)), 1, n - 2)
    va_end = _snap(int(round(n * 0.80)), tr_end + 1, n - 1)

    res: Dict[str, Any] = {"scenario": name, "total_rows": int(n), "splits": {}}
    for sname, lo, hi in [("train", 0, tr_end), ("val", tr_end, va_end), ("test", va_end, n)]:
        cnt = hi - lo
        pos = int(y_s[lo:hi].sum())
        res["splits"][sname] = {
            "n_rows": int(cnt),
            "fraction": round(cnt / n, 5),
            "n_laundering": pos,
            "laundering_rate_pct": round(100.0 * pos / cnt, 5) if cnt else 0.0,
            "min_ts": _epoch_str(int(ts_s[lo])),
            "max_ts": _epoch_str(int(ts_s[hi - 1])),
        }
    return res


def _inspect_accounts() -> tuple[Dict[str, Any], Set[tuple[str, str]], Set[tuple[str, str]]]:
    with ACCOUNTS_CSV.open("r", encoding="utf-8") as f:
        raw_header = f.readline().strip()

    acc_df = pd.read_csv(ACCOUNTS_CSV, dtype=str, keep_default_na=False)
    missing_counts = {c: int((acc_df[c].str.strip() == "").sum()) for c in acc_df.columns}
    n_dup = int(acc_df.duplicated().sum())
    n_dup_key = int(acc_df.duplicated(subset=["Bank ID", "Account Number"]).sum())

    sci_counts: Dict[str, Dict[str, Any]] = {}
    for col in acc_df.columns:
        vals = acc_df[col].str.strip()
        mask = vals.str.match(SCI_RE)
        n_match = int(mask.sum())
        if n_match > 0:
            sci_counts[col] = {
                "count": n_match,
                "examples": vals.loc[mask].head(5).tolist(),
            }
        else:
            sci_counts[col] = {"count": 0, "examples": []}

    suspect_cols = [
        c for c in acc_df.columns
        if any(k in c.lower() for k in ["label", "laund", "fraud", "target", "count", "sum", "total", "risk", "score"])
    ]
    n_entities = int(acc_df["Entity ID"].nunique()) if "Entity ID" in acc_df.columns else None

    raw_keys = set(zip(acc_df["Bank ID"].str.strip(), acc_df["Account Number"].str.strip().str.upper()))
    norm_keys = set(zip(acc_df["Bank ID"].map(_strip_zeros), acc_df["Account Number"].str.strip().str.upper()))

    report = {
        "raw_header": raw_header,
        "columns": list(acc_df.columns),
        "shape": [int(acc_df.shape[0]), int(acc_df.shape[1])],
        "missing_counts": missing_counts,
        "duplicate_rows": n_dup,
        "duplicate_bank_account_keys": n_dup_key,
        "unique_entities": n_entities,
        "scientific_notation_check": sci_counts,
        "suspect_global_or_label_columns": suspect_cols,
        "sample_bank_id_has_leading_zero": int(acc_df["Bank ID"].str.match(r"^0[0-9]+$").sum()),
    }
    return report, raw_keys, norm_keys


def _inspect_patterns(win_start_ep: int, win_end_ep: int) -> Dict[str, Any]:
    raw_headers: Counter[str] = Counter()
    norm_typologies: Counter[str] = Counter()
    tx_lines_by_typ: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    malformed_lines: List[str] = []
    orphan_lines = 0
    decimal_gt2 = 0
    max_amount_len = 0
    block_starts_in_win_has_after_tx = 0
    tx_after_win_in_inwin_block = 0
    tx_before_win = 0
    tx_after_win = 0
    tx_in_win = 0
    leading_zero_banks = 0
    blocks_total = 0
    blocks_without_end = 0

    current_typ: str | None = None
    current_block_ts: List[int] = []
    current_block_had_end = False

    def _close_block(had_end: bool) -> None:
        nonlocal current_typ, current_block_ts, blocks_total, blocks_without_end
        nonlocal block_starts_in_win_has_after_tx, tx_after_win_in_inwin_block
        if current_typ is not None:
            blocks_total += 1
            if not had_end:
                blocks_without_end += 1
            if current_block_ts:
                b_start = min(current_block_ts)
                if win_start_ep <= b_start <= win_end_ep:
                    after_cnt = sum(1 for t in current_block_ts if t > win_end_ep)
                    if after_cnt > 0:
                        block_starts_in_win_has_after_tx += 1
                        tx_after_win_in_inwin_block += after_cnt
        current_typ = None
        current_block_ts = []

    with PATTERNS_TXT.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            bm = BEGIN_RE.match(line)
            if bm:
                if current_typ is not None:
                    _close_block(had_end=False)
                raw_suffix = bm.group(1)
                raw_headers[raw_suffix.split(":", 1)[0].strip()] += 1
                current_typ = re.sub(r"\s+", "-", raw_suffix.split(":", 1)[0].strip().upper())
                norm_typologies[current_typ] += 1
                current_block_ts = []
                continue
            if END_RE.match(line):
                _close_block(had_end=True)
                continue
            if current_typ is None:
                orphan_lines += 1
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 11:
                malformed_lines.append(line[:120])
                continue
            tx_lines_by_typ[current_typ] += 1
            label_counts[parts[10]] += 1
            if re.match(r"^0[0-9]+$", parts[1]) or re.match(r"^0[0-9]+$", parts[3]):
                leading_zero_banks += 1
            for amt_s in (parts[5], parts[7]):
                if "." in amt_s:
                    int_p, dec_p = amt_s.split(".", 1)
                    if len(dec_p) > 2:
                        decimal_gt2 += 1
                    max_amount_len = max(max_amount_len, len(int_p) + len(dec_p))
            try:
                dt = datetime.strptime(parts[0], "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)
                ep = int(dt.timestamp())
                current_block_ts.append(ep)
                if ep < win_start_ep:
                    tx_before_win += 1
                elif ep > win_end_ep:
                    tx_after_win += 1
                else:
                    tx_in_win += 1
            except ValueError:
                malformed_lines.append(line[:120])

    if current_typ is not None:
        _close_block(had_end=False)

    return {
        "n_blocks": blocks_total,
        "blocks_without_explicit_end": blocks_without_end,
        "raw_header_names": dict(sorted(raw_headers.items())),
        "normalized_typology_block_counts": dict(sorted(norm_typologies.items())),
        "tx_line_counts_by_typology": dict(sorted(tx_lines_by_typ.items())),
        "total_tx_lines": int(sum(tx_lines_by_typ.values())),
        "label_values_in_patterns": dict(sorted(label_counts.items())),
        "leading_zero_bank_lines": leading_zero_banks,
        "amount_fields_gt2_decimals": decimal_gt2,
        "max_amount_significant_digits": max_amount_len,
        "tx_before_main_window": tx_before_win,
        "tx_in_main_window": tx_in_win,
        "tx_after_main_window": tx_after_win,
        "blocks_starting_in_window_with_post_day10_tx": block_starts_in_win_has_after_tx,
        "post_day10_txs_inside_inwindow_blocks": tx_after_win_in_inwin_block,
        "malformed_lines_count": len(malformed_lines),
        "malformed_examples": malformed_lines[:5],
        "orphan_lines": orphan_lines,
    }


def _compute_2hop_stats(
    from_ids: np.ndarray,
    to_ids: np.ndarray,
    ts_epoch: np.ndarray,
    is_laund: np.ndarray,
    include_self_loops: bool,
    n_samples: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build undirected incident adjacency lists storing (edge_idx, neighbor, ts_epoch)
    and count unique edges reachable in <= 2 hops from {u*, v*} with edge.ts < target.ts.
    """
    if not include_self_loops:
        keep = from_ids != to_ids
        src = from_ids[keep]
        dst = to_ids[keep]
        ts = ts_epoch[keep]
        y = is_laund[keep]
    else:
        src, dst, ts, y = from_ids, to_ids, ts_epoch, is_laund

    # Pick 30 random laundering edges in the last 20% chronologically
    n = len(ts)
    cutoff = int(n * 0.80)
    cand_indices = np.flatnonzero(y[cutoff:] == 1) + cutoff
    rng = np.random.default_rng(seed)
    if len(cand_indices) > n_samples:
        sample_idx = rng.choice(cand_indices, size=n_samples, replace=False)
    else:
        sample_idx = cand_indices

    # For fast exact 2-hop counting without storing a huge Python adjacency for 5M rows:
    # Step 1: collect hop-0 nodes ({u*, v*}) across all sampled targets
    max_t = int(ts[sample_idx].max())
    hop0_nodes: Set[int] = set()
    target_pairs = []
    for ei in sample_idx:
        u, v, t = int(src[ei]), int(dst[ei]), int(ts[ei])
        hop0_nodes.add(u)
        hop0_nodes.add(v)
        target_pairs.append((int(ei), u, v, t))

    # Restrict to edges with ts < max_t
    valid_mask = ts < max_t
    v_idx = np.flatnonzero(valid_mask)
    v_src = src[valid_mask]
    v_dst = dst[valid_mask]
    v_ts = ts[valid_mask]

    # Step 2: find all 1-hop nodes touched by hop0_nodes
    h0_arr = np.fromiter(hop0_nodes, dtype=np.int32)
    touch_h0 = np.isin(v_src, h0_arr) | np.isin(v_dst, h0_arr)
    hop1_nodes: Set[int] = set(hop0_nodes)
    hop1_nodes.update(v_src[touch_h0].tolist())
    hop1_nodes.update(v_dst[touch_h0].tolist())

    # Step 3: restrict candidate edges to those touching hop1_nodes and build small adjacency
    h1_arr = np.fromiter(hop1_nodes, dtype=np.int32)
    touch_h1 = np.isin(v_src, h1_arr) | np.isin(v_dst, h1_arr)
    c_src = v_src[touch_h1]
    c_dst = v_dst[touch_h1]
    c_ts = v_ts[touch_h1]
    c_eid = v_idx[touch_h1]

    adj: Dict[int, List[tuple[int, int, int]]] = defaultdict(list)
    for eid, u, v, t in zip(c_eid.tolist(), c_src.tolist(), c_dst.tolist(), c_ts.tolist()):
        adj[u].append((eid, v, t))
        if u != v:
            adj[v].append((eid, u, t))

    counts: List[int] = []
    for _, u0, v0, t_star in target_pairs:
        seen_edges: Set[int] = set()
        hop1_frontier: Set[int] = set()
        # Hop 1 from {u0, v0}
        for node in (u0, v0):
            for eid, nbr, et in adj.get(node, ()):
                if et < t_star:
                    seen_edges.add(eid)
                    hop1_frontier.add(nbr)
        # Hop 2 from hop1_frontier (note: edges touching hop1 nodes whose ts < t*)
        for node in hop1_frontier:
            if node in (u0, v0):
                continue
            for eid, _, et in adj.get(node, ()):
                if et < t_star:
                    seen_edges.add(eid)
        counts.append(len(seen_edges))

    arr = np.asarray(counts, dtype=np.int64)
    return {
        "include_self_loops": include_self_loops,
        "n_sampled_targets": int(len(arr)),
        "min": int(arr.min()) if len(arr) else 0,
        "p25": float(np.percentile(arr, 25)) if len(arr) else 0.0,
        "median": float(np.median(arr)) if len(arr) else 0.0,
        "p75": float(np.percentile(arr, 75)) if len(arr) else 0.0,
        "p95": float(np.percentile(arr, 95)) if len(arr) else 0.0,
        "max": int(arr.max()) if len(arr) else 0,
        "mean": round(float(arr.mean()), 2) if len(arr) else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[EDA] Checking HI-Small_accounts.csv...")
    acc_report, acc_raw_keys, acc_norm_keys = _inspect_accounts()

    print("[EDA] Reading HI-Small_Trans.csv raw header & full table...")
    with TRANS_CSV.open("r", encoding="utf-8") as f:
        trans_raw_header = f.readline().strip()

    df = pd.read_csv(
        TRANS_CSV,
        dtype={
            "Timestamp": str,
            "From Bank": str,
            "Account": str,
            "To Bank": str,
            "Account.1": str,
            "Receiving Currency": str,
            "Payment Currency": str,
            "Payment Format": str,
            "Amount Received": np.float64,
            "Amount Paid": np.float64,
            "Is Laundering": np.int8,
        },
        low_memory=False,
    )
    print(f"[EDA] Loaded Trans shape={df.shape} in {time.perf_counter() - t0:.1f}s")

    missing_trans = {c: int(df[c].isna().sum()) for c in df.columns}
    n_dup_trans = int(df.duplicated().sum())

    # Bank/Account raw vs stripped key match against accounts.csv
    fb_raw = df["From Bank"].astype(str).str.strip()
    fa_raw = df["Account"].astype(str).str.strip().str.upper()
    tb_raw = df["To Bank"].astype(str).str.strip()
    ta_raw = df["Account.1"].astype(str).str.strip().str.upper()

    fb_norm = fb_raw.map(_strip_zeros)
    tb_norm = tb_raw.map(_strip_zeros)

    unique_from_raw = set(zip(fb_raw, fa_raw))
    unique_to_raw = set(zip(tb_raw, ta_raw))
    unique_from_norm = set(zip(fb_norm, fa_raw))
    unique_to_norm = set(zip(tb_norm, ta_raw))
    all_raw_nodes = unique_from_raw | unique_to_raw
    all_norm_nodes = unique_from_norm | unique_to_norm

    key_match = {
        "trans_unique_nodes_raw": len(all_raw_nodes),
        "trans_unique_nodes_stripped": len(all_norm_nodes),
        "from_matched_raw_pct": round(100.0 * len(unique_from_raw & acc_raw_keys) / max(1, len(unique_from_raw)), 4),
        "to_matched_raw_pct": round(100.0 * len(unique_to_raw & acc_raw_keys) / max(1, len(unique_to_raw)), 4),
        "all_matched_raw_pct": round(100.0 * len(all_raw_nodes & acc_raw_keys) / max(1, len(all_raw_nodes)), 4),
        "from_matched_stripped_pct": round(100.0 * len(unique_from_norm & acc_norm_keys) / max(1, len(unique_from_norm)), 4),
        "to_matched_stripped_pct": round(100.0 * len(unique_to_norm & acc_norm_keys) / max(1, len(unique_to_norm)), 4),
        "all_matched_stripped_pct": round(100.0 * len(all_norm_nodes & acc_norm_keys) / max(1, len(all_norm_nodes)), 4),
        "trans_from_bank_has_leading_zero": int(fb_raw.str.match(r"^0[0-9]+$").sum()),
        "trans_to_bank_has_leading_zero": int(tb_raw.str.match(r"^0[0-9]+$").sum()),
        "trans_unique_banks_stripped": int(len(set(fb_norm) | set(tb_norm))),
    }

    # Timestamps & daily stats
    print("[EDA] Parsing timestamps & computing daily stats...")
    ts_epoch = _parse_ts_epoch(df["Timestamp"])
    win_start_ep = int(datetime.strptime(WIN_START_STR, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    win_end_ep = int(datetime.strptime(WIN_END_STR, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    y = df["Is Laundering"].to_numpy(dtype=np.int8)

    day_series = pd.to_datetime(ts_epoch, unit="s", utc=True).strftime("%Y-%m-%d")
    daily_df = (
        pd.DataFrame({"day": day_series, "is_laundering": y})
        .groupby("day", sort=True)["is_laundering"]
        .agg(n_rows="count", n_laundering="sum")
        .reset_index()
    )
    daily_df["laundering_rate_pct"] = (100.0 * daily_df["n_laundering"] / daily_df["n_rows"]).round(4)

    before_m = ts_epoch < win_start_ep
    in_m = (ts_epoch >= win_start_ep) & (ts_epoch <= win_end_ep)
    after_m = ts_epoch > win_end_ep

    def _mstats(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(mask.sum())
        pos = int(y[mask].sum())
        return {
            "n_rows": cnt,
            "n_laundering": pos,
            "laundering_rate_pct": round(100.0 * pos / cnt, 4) if cnt else 0.0,
        }

    window_stats = {
        "min_ts": _epoch_str(int(ts_epoch.min())),
        "max_ts": _epoch_str(int(ts_epoch.max())),
        "before_2022_09_01": _mstats(before_m),
        "inside_2022_09_01_to_10": _mstats(in_m),
        "after_2022_09_10": _mstats(after_m),
        "daily_breakdown": daily_df.to_dict(orient="records"),
    }

    split_all = _split_estimate(ts_epoch, y, "keep_all_rows")
    split_win = _split_estimate(ts_epoch[in_m], y[in_m], "strict_window_01_to_10")

    # Payment format, self-loops, currencies, amounts
    print("[EDA] Computing Payment Format, self-loop, currency & amount stats...")
    is_self_loop = (fb_norm.to_numpy() == tb_norm.to_numpy()) & (fa_raw.to_numpy() == ta_raw.to_numpy())
    fmt_df = (
        pd.DataFrame({
            "payment_format": df["Payment Format"].astype(str).str.strip(),
            "is_laundering": y,
            "is_self_loop": is_self_loop.astype(np.int8),
        })
        .groupby("payment_format", sort=True)
        .agg(
            n_rows=("is_laundering", "count"),
            n_laundering=("is_laundering", "sum"),
            n_self_loop=("is_self_loop", "sum"),
            n_self_loop_laundering=("is_laundering", lambda s: int(s.to_numpy()[is_self_loop[s.index]].sum())),
        )
        .reset_index()
    )
    fmt_df["share_pct"] = (100.0 * fmt_df["n_rows"] / len(df)).round(4)
    fmt_df["laundering_rate_pct"] = (100.0 * fmt_df["n_laundering"] / fmt_df["n_rows"]).round(4)
    fmt_df["self_loop_rate_pct"] = (100.0 * fmt_df["n_self_loop"] / fmt_df["n_rows"]).round(4)

    rec_curr = df["Receiving Currency"].astype(str).str.strip()
    pay_curr = df["Payment Currency"].astype(str).str.strip()
    cross_curr_mask = (rec_curr != pay_curr).to_numpy()
    amt_paid = df["Amount Paid"].to_numpy(dtype=np.float64)
    amt_recv = df["Amount Received"].to_numpy(dtype=np.float64)

    # Check float32 precision drift for laundering rows
    laund_paid = amt_paid[y == 1]
    laund_recv = amt_recv[y == 1]
    paid_f32_drift = int((np.abs(np.round(laund_paid.astype(np.float32).astype(np.float64), 2) - np.round(laund_paid, 2)) > 0.001).sum())
    recv_f32_drift = int((np.abs(np.round(laund_recv.astype(np.float32).astype(np.float64), 2) - np.round(laund_recv, 2)) > 0.001).sum())

    # Inspect patterns.txt
    print("[EDA] Parsing HI-Small_Patterns.txt...")
    patterns_report = _inspect_patterns(win_start_ep, win_end_ep)

    # 2-hop causal subgraph size (sampled on last 20% chronologically)
    print("[EDA] Estimating 2-hop causal subgraph size (30 laundering samples)...")
    node_codes, _ = pd.factorize(
        pd.concat([fb_norm + "_" + fa_raw, tb_norm + "_" + ta_raw], ignore_index=True),
        sort=False,
    )
    from_ids = node_codes[:len(df)].astype(np.int32)
    to_ids = node_codes[len(df):].astype(np.int32)
    order = np.argsort(ts_epoch, kind="mergesort")
    from_s, to_s, ts_s, y_s = from_ids[order], to_ids[order], ts_epoch[order], y[order]

    hop2_with_sl = _compute_2hop_stats(from_s, to_s, ts_s, y_s, include_self_loops=True, n_samples=30, seed=42)
    hop2_no_sl = _compute_2hop_stats(from_s, to_s, ts_s, y_s, include_self_loops=False, n_samples=30, seed=42)

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "elapsed_sec": elapsed,
        "trans_csv": {
            "raw_header": trans_raw_header,
            "columns_after_pandas": list(df.columns),
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "missing_counts": missing_trans,
            "duplicate_rows": n_dup_trans,
            "total_self_loops": int(is_self_loop.sum()),
            "total_self_loop_pct": round(100.0 * float(is_self_loop.sum()) / len(df), 4),
            "receiving_currencies": sorted(rec_curr.unique().tolist()),
            "payment_currencies": sorted(pay_curr.unique().tolist()),
            "cross_currency_count": int(cross_curr_mask.sum()),
            "cross_currency_pct": round(100.0 * float(cross_curr_mask.sum()) / len(df), 4),
            "amount_paid_stats": {
                "min": float(np.min(amt_paid)),
                "p25": float(np.percentile(amt_paid, 25)),
                "median": float(np.median(amt_paid)),
                "p75": float(np.percentile(amt_paid, 75)),
                "p99": float(np.percentile(amt_paid, 99)),
                "max": float(np.max(amt_paid)),
            },
            "laundering_float32_rounding_drift_paid": paid_f32_drift,
            "laundering_float32_rounding_drift_recv": recv_f32_drift,
            "payment_format_breakdown": fmt_df.to_dict(orient="records"),
        },
        "accounts_csv": acc_report,
        "key_match_trans_vs_accounts": key_match,
        "window_and_daily": window_stats,
        "split_estimates": {
            "keep_all_rows": split_all,
            "strict_window_01_to_10": split_win,
        },
        "patterns_txt": patterns_report,
        "subgraph_2hop_causal_30_samples": {
            "with_self_loops": hop2_with_sl,
            "without_self_loops": hop2_no_sl,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[EDA] Saved report to {OUT_JSON} ({elapsed:.1f}s)")
    print(json.dumps({
        "trans_shape": report["trans_csv"]["shape"],
        "trans_dup": n_dup_trans,
        "accounts_shape": acc_report["shape"],
        "accounts_sci_notation": acc_report["scientific_notation_check"],
        "key_match": key_match,
        "window_summary": {k: v for k, v in window_stats.items() if k != "daily_breakdown"},
        "split_keep_all": split_all["splits"],
        "split_strict_window": split_win["splits"],
        "laund_float32_drift": {"paid": paid_f32_drift, "recv": recv_f32_drift},
        "patterns": patterns_report,
        "hop2_with_sl": hop2_with_sl,
        "hop2_no_sl": hop2_no_sl,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


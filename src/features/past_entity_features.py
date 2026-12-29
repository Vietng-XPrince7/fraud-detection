"""
Strictly causal 1-hop & velocity feature builder for V2 XGBoost baseline.

Causality lock (enforced identically across Train, Val, and Test):
    All transactions sharing the same timestamp t read ONLY state accumulated
    from timestamps strictly < t. Only AFTER every transaction at minute t has
    been featurized are the transactions of minute t committed into entity state.

Performance note for ~5M rows:
    Uses flat NumPy arrays indexed by integer node_id (0..V-1) for cumulative
    degrees, sums, and last timestamps, plus lightweight per-node deque sliding
    windows (1h, 6h, 24h) — avoiding DataFrame groupbys inside loops.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features.fx_converter import FXConverter

CATEGORICAL_COLS = ("payment_format", "receiving_currency", "payment_currency")


def fit_categorical_vocabs(train_df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Fit categorical -> int ID mappings strictly on Train (unseen values map to -1)."""
    vocabs: Dict[str, Dict[str, int]] = {}
    for col in CATEGORICAL_COLS:
        cats = sorted(train_df[col].astype(str).unique().tolist())
        vocabs[col] = {c: i for i, c in enumerate(cats)}
    return vocabs


def compute_past_entity_features(
    df: pd.DataFrame,
    fx_converter: FXConverter,
    cat_vocabs: Dict[str, Dict[str, int]],
    velocity_windows_sec: Sequence[int] = (3600, 21600, 86400),
    num_nodes: int | None = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Compute strictly past entity & transaction features in chronological timestamp buckets.

    Args:
        df: Transactions DataFrame sorted chronologically (ts_epoch, tx_seq).
        fx_converter: FXConverter fitted strictly on Train.
        cat_vocabs: Categorical vocabularies fitted strictly on Train.
        velocity_windows_sec: Sliding past window sizes in seconds (default 1h, 6h, 24h).
        num_nodes: Optional upper bound on node IDs (defaults to max node_id + 1).

    Returns:
        (feature_df, amount_paid_usd_array) aligned row-for-row with df sorted by (ts_epoch, tx_seq).
    """
    ordered = df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    if n == 0:
        return pd.DataFrame(), np.empty(0, dtype=np.float64)

    windows = sorted(int(w) for w in velocity_windows_sec)
    max_w = windows[-1]
    w_labels = [f"{w // 3600}h" if w % 3600 == 0 else f"{w}s" for w in windows]

    from_ids = ordered["from_node_id"].to_numpy(dtype=np.int32)
    to_ids = ordered["to_node_id"].to_numpy(dtype=np.int32)
    ts_arr = ordered["ts_epoch"].to_numpy(dtype=np.int64)

    if num_nodes is None:
        v_count = int(max(from_ids.max(), to_ids.max())) + 1
    else:
        v_count = int(num_nodes)

    # FX & transaction-level features (float64 conversion -> log1p)
    fx_feats = fx_converter.transform_amounts(ordered)
    amt_usd = fx_feats["amount_paid_usd"]

    # Flat NumPy state arrays (updated strictly AFTER each timestamp bucket!)
    out_deg = np.zeros(v_count, dtype=np.int32)
    in_deg = np.zeros(v_count, dtype=np.int32)
    out_sum = np.zeros(v_count, dtype=np.float64)
    in_sum = np.zeros(v_count, dtype=np.float64)
    last_out_ts = np.full(v_count, -1, dtype=np.int64)
    last_in_ts = np.full(v_count, -1, dtype=np.int64)

    # Lightweight partner sets & O(1) amortized sliding window running sums per node
    # Each window stores: dq[(ts, amt)] and running_sum float (each tx pushed/popped at most once -> O(N)!)
    out_partners: Dict[int, set[int]] = {}
    in_partners: Dict[int, set[int]] = {}
    n_win = len(windows)
    out_deques: List[Dict[int, Deque[Tuple[int, float]]]] = [{} for _ in range(n_win)]
    out_wsum: List[np.ndarray] = [np.zeros(v_count, dtype=np.float64) for _ in range(n_win)]
    in_deques: List[Dict[int, Deque[Tuple[int, float]]]] = [{} for _ in range(n_win)]
    in_wsum: List[np.ndarray] = [np.zeros(v_count, dtype=np.float64) for _ in range(n_win)]

    # Pre-allocate output arrays
    f_out_deg = np.zeros(n, dtype=np.float32)
    f_in_deg = np.zeros(n, dtype=np.float32)
    f_out_uniq = np.zeros(n, dtype=np.float32)
    t_in_deg = np.zeros(n, dtype=np.float32)
    t_out_deg = np.zeros(n, dtype=np.float32)
    t_in_uniq = np.zeros(n, dtype=np.float32)

    f_amt_over_mean = np.zeros(n, dtype=np.float32)
    t_amt_over_mean = np.zeros(n, dtype=np.float32)
    f_secs_last = np.full(n, -1.0, dtype=np.float32)
    t_secs_last = np.full(n, -1.0, dtype=np.float32)

    f_win_cnt = np.zeros((n_win, n), dtype=np.float32)
    f_win_usd = np.zeros((n_win, n), dtype=np.float64)
    t_win_cnt = np.zeros((n_win, n), dtype=np.float32)
    t_win_usd = np.zeros((n_win, n), dtype=np.float64)

    # Identify strict timestamp bucket boundaries
    change_idx = np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    from_ids_l = from_ids.tolist()
    to_ids_l = to_ids.tolist()
    amt_usd_l = amt_usd.tolist()

    for s, e in zip(starts.tolist(), ends.tolist()):
        t_now = int(ts_arr[s])

        # PHASE 1: READ-ONLY pass using strictly past state (< t_now)
        for i in range(s, e):
            u = from_ids_l[i]
            v = to_ids_l[i]
            amt = amt_usd_l[i]

            ud = int(out_deg[u])
            vd = int(in_deg[v])
            f_out_deg[i] = ud
            f_in_deg[i] = in_deg[u]
            t_in_deg[i] = vd
            t_out_deg[i] = out_deg[v]

            up = out_partners.get(u)
            vp = in_partners.get(v)
            f_out_uniq[i] = len(up) if up is not None else 0.0
            t_in_uniq[i] = len(vp) if vp is not None else 0.0

            if ud > 0:
                mean_u = out_sum[u] / ud
                val_u = amt / (mean_u if mean_u > 1e-6 else 1e-6)
                f_amt_over_mean[i] = 1e6 if val_u > 1e6 else (0.0 if val_u < 0.0 else val_u)
            else:
                f_amt_over_mean[i] = 1.0

            if vd > 0:
                mean_v = in_sum[v] / vd
                val_v = amt / (mean_v if mean_v > 1e-6 else 1e-6)
                t_amt_over_mean[i] = 1e6 if val_v > 1e6 else (0.0 if val_v < 0.0 else val_v)
            else:
                t_amt_over_mean[i] = 1.0

            lu = int(last_out_ts[u])
            lv = int(last_in_ts[v])
            f_secs_last[i] = float(t_now - lu) if lu >= 0 else -1.0
            t_secs_last[i] = float(t_now - lv) if lv >= 0 else -1.0

            # O(1) amortized velocity windows for sender u & receiver v (strictly < t_now)
            for wi in range(n_win):
                cutoff = t_now - windows[wi]
                dq_u = out_deques[wi].get(u)
                if dq_u:
                    ws_u = out_wsum[wi]
                    su = ws_u[u]
                    while dq_u and dq_u[0][0] < cutoff:
                        su -= dq_u.popleft()[1]
                    if su < 0.0:
                        su = 0.0
                    ws_u[u] = su
                    f_win_cnt[wi, i] = len(dq_u)
                    f_win_usd[wi, i] = su

                dq_v = in_deques[wi].get(v)
                if dq_v:
                    ws_v = in_wsum[wi]
                    sv = ws_v[v]
                    while dq_v and dq_v[0][0] < cutoff:
                        sv -= dq_v.popleft()[1]
                    if sv < 0.0:
                        sv = 0.0
                    ws_v[v] = sv
                    t_win_cnt[wi, i] = len(dq_v)
                    t_win_usd[wi, i] = sv

        # PHASE 2: COMMIT pass — update entity state AFTER entire minute t_now is read
        for i in range(s, e):
            u = from_ids_l[i]
            v = to_ids_l[i]
            amt = amt_usd_l[i]

            out_deg[u] += 1
            in_deg[v] += 1
            out_sum[u] += amt
            in_sum[v] += amt
            last_out_ts[u] = t_now
            last_in_ts[v] = t_now

            up = out_partners.get(u)
            if up is None:
                out_partners[u] = {v}
            else:
                up.add(v)

            vp = in_partners.get(v)
            if vp is None:
                in_partners[v] = {u}
            else:
                vp.add(u)

            for wi in range(n_win):
                d_out = out_deques[wi]
                dq_u = d_out.get(u)
                if dq_u is None:
                    d_out[u] = deque([(t_now, amt)])
                else:
                    dq_u.append((t_now, amt))
                out_wsum[wi][u] += amt

                d_in = in_deques[wi]
                dq_v = d_in.get(v)
                if dq_v is None:
                    d_in[v] = deque([(t_now, amt)])
                else:
                    dq_v.append((t_now, amt))
                in_wsum[wi][v] += amt

    # Time-of-day / day-of-week cyclic features (purely from current tx timestamp)
    hours = ((ts_arr % 86400) / 3600.0).astype(np.float64)
    hour_sin = np.sin(2.0 * np.pi * hours / 24.0).astype(np.float32)
    hour_cos = np.cos(2.0 * np.pi * hours / 24.0).astype(np.float32)
    day_of_week = ((ts_arr // 86400 + 3) % 7).astype(np.int8)  # 1970-01-01 was Thursday (3)

    is_self_loop = (from_ids == to_ids).astype(np.int8)

    data: Dict[str, np.ndarray] = {
        "log1p_amount_paid_usd": fx_feats["log1p_amount_paid_usd"].astype(np.float32),
        "log1p_amount_received_usd": fx_feats["log1p_amount_received_usd"].astype(np.float32),
        "fx_spread_ratio": fx_feats["fx_spread_ratio"].astype(np.float32),
        "is_cross_currency": fx_feats["is_cross_currency"].astype(np.float32),
        "is_self_loop": is_self_loop.astype(np.float32),
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_of_week": day_of_week.astype(np.float32),
        "from_out_deg_past": f_out_deg,
        "from_in_deg_past": f_in_deg,
        "from_unique_out_partners_past": f_out_uniq,
        "to_in_deg_past": t_in_deg,
        "to_out_deg_past": t_out_deg,
        "to_unique_in_partners_past": t_in_uniq,
        "from_amt_over_mean_out": np.log1p(f_amt_over_mean).astype(np.float32),
        "to_amt_over_mean_in": np.log1p(t_amt_over_mean).astype(np.float32),
        "from_secs_since_last_out": f_secs_last,
        "to_secs_since_last_in": t_secs_last,
    }

    for col in CATEGORICAL_COLS:
        vocab = cat_vocabs[col]
        data[f"{col}_id"] = ordered[col].astype(str).map(vocab).fillna(-1).to_numpy(dtype=np.float32)

    for wi, lbl in enumerate(w_labels):
        data[f"from_out_cnt_{lbl}"] = f_win_cnt[wi]
        data[f"from_out_usd_log1p_{lbl}"] = np.log1p(f_win_usd[wi]).astype(np.float32)
        data[f"to_in_cnt_{lbl}"] = t_win_cnt[wi]
        data[f"to_in_usd_log1p_{lbl}"] = np.log1p(t_win_usd[wi]).astype(np.float32)

    feat_df = pd.DataFrame(data)
    return feat_df, amt_usd


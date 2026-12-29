"""
Directed Multigraph builder for IBM AML HI-Small.

Design decisions (locked from Mốc 1.5 & 2.5):
1. Self-loops (e.g. 481K Reinvestment rows, 0% laundering) are EXCLUDED from the
   message-passing graph, while 100% of transactions (including 11 ACH laundering
   self-loops) are retained as TARGET edges for scoring so GNN compares 1-to-1
   with XGBoost on the exact same Test rows.
2. Message-passing edges include BOTH forward (u -> v, is_reverse=0.0) and
   reverse (v -> u, is_reverse=1.0) edges sharing the same `orig_tx_id`, allowing
   the GNN to distinguish FAN-IN, FAN-OUT, CYCLE, SCATTER-GATHER, and BIPARTITE.
3. Bank_ID uses a compact integer vocabulary (0 = UNKNOWN) fitted strictly on Train
   for a small nn.Embedding — NEVER one-hot (30,470 unique banks!).
4. All continuous amount features are computed in float64 via FXConverter (Train-only)
   before log1p / downcast to float32 edge tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.temporal_split import SPLIT_TRAIN
from src.features.fx_converter import FXConverter
from src.features.past_entity_features import CATEGORICAL_COLS, fit_categorical_vocabs

EDGE_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_amount_paid_usd",
    "log1p_amount_received_usd",
    "fx_spread_ratio",
    "is_cross_currency",
    "is_self_loop",
    "payment_format_id",
    "receiving_currency_id",
    "payment_currency_id",
    "hour_sin",
    "hour_cos",
    "is_reverse",
)


def fit_bank_vocab(train_df: pd.DataFrame) -> Dict[str, int]:
    """Fit Bank_ID -> int mapping strictly on Train (0 is reserved for UNKNOWN)."""
    banks = sorted(
        set(train_df["from_bank"].astype(str).unique().tolist())
        | set(train_df["to_bank"].astype(str).unique().tolist())
    )
    return {b: i + 1 for i, b in enumerate(banks)}


def _build_edge_attr_matrix(
    df: pd.DataFrame,
    fx_converter: FXConverter,
    cat_vocabs: Dict[str, Dict[str, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build float32 edge feature matrix (with is_reverse=0.0) and float64 amount_paid_usd."""
    fx_feats = fx_converter.transform_amounts(df)
    amt_usd = fx_feats["amount_paid_usd"]
    ts_arr = df["ts_epoch"].to_numpy(dtype=np.int64)
    from_ids = df["from_node_id"].to_numpy(dtype=np.int32)
    to_ids = df["to_node_id"].to_numpy(dtype=np.int32)

    hours = ((ts_arr % 86400) / 3600.0).astype(np.float64)
    hour_sin = np.sin(2.0 * np.pi * hours / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hours / 24.0)
    is_self_loop = (from_ids == to_ids).astype(np.float64)

    cols: List[np.ndarray] = [
        fx_feats["log1p_amount_paid_usd"],
        fx_feats["log1p_amount_received_usd"],
        fx_feats["fx_spread_ratio"],
        fx_feats["is_cross_currency"].astype(np.float64),
        is_self_loop,
    ]
    for col in CATEGORICAL_COLS:
        vocab = cat_vocabs[col]
        # Shift by +1 so unseen -> 0, normalize lightly by vocab size
        codes = df[col].astype(str).map(vocab).fillna(-1).to_numpy(dtype=np.float64) + 1.0
        scale = float(max(1, len(vocab)))
        cols.append(codes / scale)

    cols.append(hour_sin)
    cols.append(hour_cos)
    cols.append(np.zeros(len(df), dtype=np.float64))  # is_reverse = 0.0 for forward/target edges

    edge_attr = np.column_stack(cols).astype(np.float32)
    return edge_attr, amt_usd


@dataclass
class CausalMultigraph:
    """Compact NumPy-backed directed multigraph separating target edges from MP edges."""

    num_nodes: int
    num_banks: int  # including bucket 0 = UNKNOWN
    node_bank_idx: np.ndarray  # [num_nodes], int64

    # ALL target transactions (100% of rows, including self-loops)
    target_src: np.ndarray  # [N], int32
    target_dst: np.ndarray  # [N], int32
    target_edge_attr: np.ndarray  # [N, F], float32 (is_reverse=0.0)
    target_ts_epoch: np.ndarray  # [N], int64
    target_tx_seq: np.ndarray  # [N], int64
    target_tx_id: np.ndarray  # [N], int64
    target_y: np.ndarray  # [N], int8
    target_split: np.ndarray  # [N], int8
    target_amount_usd: np.ndarray  # [N], float64

    # Message-passing edges: NO self-loops; contains forward (0) AND reverse (1) edges
    mp_src: np.ndarray  # [2*M], int32
    mp_dst: np.ndarray  # [2*M], int32
    mp_edge_attr: np.ndarray  # [2*M, F], float32
    mp_ts_epoch: np.ndarray  # [2*M], int64
    mp_tx_seq: np.ndarray  # [2*M], int64
    mp_orig_tx_id: np.ndarray  # [2*M], int64
    mp_is_reverse: np.ndarray  # [2*M], int8

    edge_feature_names: Tuple[str, ...] = EDGE_FEATURE_NAMES

    def to_pyg_data(self):
        """Convert message-passing graph into a PyTorch Geometric Data object (for Modal/PyG)."""
        import torch
        from torch_geometric.data import Data

        edge_index = torch.tensor(np.vstack([self.mp_src, self.mp_dst]), dtype=torch.long)
        data = Data(
            num_nodes=self.num_nodes,
            edge_index=edge_index,
            edge_attr=torch.tensor(self.mp_edge_attr, dtype=torch.float32),
            time=torch.tensor(self.mp_ts_epoch, dtype=torch.long),
            tx_seq=torch.tensor(self.mp_tx_seq, dtype=torch.long),
            orig_tx_id=torch.tensor(self.mp_orig_tx_id, dtype=torch.long),
            bank_idx=torch.tensor(self.node_bank_idx, dtype=torch.long),
        )
        return data


def build_causal_multigraph(
    tx_df: pd.DataFrame,
    fx_converter: FXConverter | None = None,
    cat_vocabs: Dict[str, Dict[str, int]] | None = None,
    bank_vocab: Dict[str, int] | None = None,
    base_currency: str = "US Dollar",
) -> Tuple[CausalMultigraph, FXConverter, Dict[str, Dict[str, int]], Dict[str, int]]:
    """
    Build a CausalMultigraph from normalized transactions DataFrame.
    Fits FXConverter, categorical vocabs, and bank vocab strictly on Train if not provided.
    """
    ordered = tx_df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    train_df = ordered.loc[ordered["split"] == SPLIT_TRAIN]

    if fx_converter is None:
        fx_converter = FXConverter(base_currency=base_currency).fit(train_df)
    if cat_vocabs is None:
        cat_vocabs = fit_categorical_vocabs(train_df)
    if bank_vocab is None:
        bank_vocab = fit_bank_vocab(train_df)

    from_ids = ordered["from_node_id"].to_numpy(dtype=np.int32)
    to_ids = ordered["to_node_id"].to_numpy(dtype=np.int32)
    num_nodes = int(max(from_ids.max(), to_ids.max())) + 1

    # Safe static node -> bank mapping (0 = UNKNOWN for unseen Val/Test banks)
    node_bank_idx = np.zeros(num_nodes, dtype=np.int64)
    fb_codes = ordered["from_bank"].astype(str).map(bank_vocab).fillna(0).to_numpy(dtype=np.int64)
    tb_codes = ordered["to_bank"].astype(str).map(bank_vocab).fillna(0).to_numpy(dtype=np.int64)
    node_bank_idx[from_ids] = fb_codes
    node_bank_idx[to_ids] = tb_codes

    target_edge_attr, amt_usd = _build_edge_attr_matrix(ordered, fx_converter, cat_vocabs)
    ts_arr = ordered["ts_epoch"].to_numpy(dtype=np.int64)
    seq_arr = ordered["tx_seq"].to_numpy(dtype=np.int64)
    tx_id_arr = ordered["tx_id"].to_numpy(dtype=np.int64)
    y_arr = ordered["is_laundering"].to_numpy(dtype=np.int8)
    split_arr = ordered["split"].to_numpy(dtype=np.int8)

    # Message-passing edges: strictly EXCLUDE self-loops, ADD reverse edges with is_reverse=1.0
    non_sl = from_ids != to_ids
    fwd_src = from_ids[non_sl]
    fwd_dst = to_ids[non_sl]
    fwd_attr = target_edge_attr[non_sl]
    fwd_ts = ts_arr[non_sl]
    fwd_seq = seq_arr[non_sl]
    fwd_txid = tx_id_arr[non_sl]

    rev_attr = fwd_attr.copy()
    rev_attr[:, -1] = 1.0  # is_reverse flag

    mp_src = np.concatenate([fwd_src, fwd_dst])
    mp_dst = np.concatenate([fwd_dst, fwd_src])
    mp_edge_attr = np.vstack([fwd_attr, rev_attr])
    mp_ts_epoch = np.concatenate([fwd_ts, fwd_ts])
    mp_tx_seq = np.concatenate([fwd_seq, fwd_seq])
    mp_orig_tx_id = np.concatenate([fwd_txid, fwd_txid])
    mp_is_reverse = np.concatenate(
        [np.zeros(len(fwd_src), dtype=np.int8), np.ones(len(fwd_src), dtype=np.int8)]
    )

    graph = CausalMultigraph(
        num_nodes=num_nodes,
        num_banks=len(bank_vocab) + 1,  # 0 = UNKNOWN
        node_bank_idx=node_bank_idx,
        target_src=from_ids,
        target_dst=to_ids,
        target_edge_attr=target_edge_attr,
        target_ts_epoch=ts_arr,
        target_tx_seq=seq_arr,
        target_tx_id=tx_id_arr,
        target_y=y_arr,
        target_split=split_arr,
        target_amount_usd=amt_usd,
        mp_src=mp_src,
        mp_dst=mp_dst,
        mp_edge_attr=mp_edge_attr,
        mp_ts_epoch=mp_ts_epoch,
        mp_tx_seq=mp_tx_seq,
        mp_orig_tx_id=mp_orig_tx_id,
        mp_is_reverse=mp_is_reverse,
    )
    return graph, fx_converter, cat_vocabs, bank_vocab


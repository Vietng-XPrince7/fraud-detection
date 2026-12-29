"""
Unit tests for Mốc 3: Directed Multigraph GNN causality, self-loop exclusion,
super-hub fanout cap, disjoint batching, Platt calibration preference, and Fusion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.ibm_aml_loader import load_ibm_aml
from src.data.synthetic_mini import generate_synthetic_aml
from src.data.temporal_split import SPLIT_TEST, SPLIT_TRAIN, assign_temporal_split
from src.graph.graph_builder import build_causal_multigraph
from src.graph.temporal_sampler import CausalTemporalSampler
from src.models.calibrate_fusion import fit_and_select_calibrator, fit_optional_fusion

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src.models.gnn_aml import DirectedMultigraphGNN  # noqa: E402


def _make_manual_df_with_hub_and_self_loop() -> pd.DataFrame:
    """
    Construct a tiny controlled dataset containing:
    - 1 super-hub node (node 0) receiving 50 historical transactions at distinct timestamps.
    - 1 self-loop target edge (0 -> 0) at t=10000.
    - Same-minute (t=10000) and future (t=10060) transactions touching node 0.
    """
    rows = []
    # 50 past edges to/from hub node 0 (ts 1000 .. 3940, step 60s)
    for i in range(50):
        rows.append({
            "tx_id": i,
            "tx_seq": i,
            "ts_epoch": 1000 + i * 60,
            "timestamp_str": f"2022-09-01 00:{i % 60:02d}:00",
            "from_bank": "1",
            "from_account": f"N{i + 1}",
            "to_bank": "1",
            "to_account": "HUB",
            "from_node": f"1_N{i + 1}",
            "to_node": "1_HUB",
            "from_node_id": i + 1,
            "to_node_id": 0,
            "amount_received": 100.0 + i,
            "receiving_currency": "US Dollar",
            "amount_paid": 100.0 + i,
            "payment_currency": "US Dollar",
            "payment_format": "ACH",
            "is_laundering": 1 if i % 10 == 0 else 0,
            "split": SPLIT_TRAIN if i < 35 else SPLIT_TEST,
        })

    # Same-minute edge (MUST be excluded from causal context of target at t=10000!)
    rows.append({
        "tx_id": 50, "tx_seq": 50, "ts_epoch": 10000,
        "timestamp_str": "2022-09-01 02:46:00",
        "from_bank": "1", "from_account": "SAME_MIN", "to_bank": "1", "to_account": "HUB",
        "from_node": "1_SAME_MIN", "to_node": "1_HUB", "from_node_id": 51, "to_node_id": 0,
        "amount_received": 999999.0, "receiving_currency": "US Dollar",
        "amount_paid": 999999.0, "payment_currency": "US Dollar",
        "payment_format": "ACH", "is_laundering": 1, "split": SPLIT_TEST,
    })

    # Target self-loop edge at t=10000 (MUST remain a target edge, NEVER in MP graph!)
    rows.append({
        "tx_id": 51, "tx_seq": 51, "ts_epoch": 10000,
        "timestamp_str": "2022-09-01 02:46:00",
        "from_bank": "1", "from_account": "HUB", "to_bank": "1", "to_account": "HUB",
        "from_node": "1_HUB", "to_node": "1_HUB", "from_node_id": 0, "to_node_id": 0,
        "amount_received": 500.0, "receiving_currency": "US Dollar",
        "amount_paid": 500.0, "payment_currency": "US Dollar",
        "payment_format": "ACH", "is_laundering": 1, "split": SPLIT_TEST,
    })

    # Future edge at t=10060 (MUST be excluded from causal context of target at t=10000!)
    rows.append({
        "tx_id": 52, "tx_seq": 52, "ts_epoch": 10060,
        "timestamp_str": "2022-09-01 02:47:00",
        "from_bank": "1", "from_account": "FUTURE", "to_bank": "1", "to_account": "HUB",
        "from_node": "1_FUTURE", "to_node": "1_HUB", "from_node_id": 52, "to_node_id": 0,
        "amount_received": 888888.0, "receiving_currency": "US Dollar",
        "amount_paid": 888888.0, "payment_currency": "US Dollar",
        "payment_format": "ACH", "is_laundering": 1, "split": SPLIT_TEST,
    })
    return pd.DataFrame(rows)


def test_strictly_past_sampler_excludes_same_minute_and_future():
    df = _make_manual_df_with_hub_and_self_loop()
    graph, _, _, _ = build_causal_multigraph(df)
    sampler = CausalTemporalSampler(graph)

    # Target is self-loop row (tx_id == 51, ts=10000, seq=51)
    target_idx = int(np.flatnonzero(graph.target_tx_id == 51)[0])
    e_idxs, _, _, _ = sampler.sample_subgraph_for_target(target_idx, num_neighbors=(15, 10))

    assert len(e_idxs) > 0
    assert (graph.mp_ts_epoch[e_idxs] < graph.target_ts_epoch[target_idx]).all()
    assert (graph.mp_tx_seq[e_idxs] < graph.target_tx_seq[target_idx]).all()
    # Same-minute (50) and future (52) must NEVER appear
    orig_ids = set(graph.mp_orig_tx_id[e_idxs].tolist())
    assert 50 not in orig_ids
    assert 52 not in orig_ids


def test_self_loop_excluded_from_mp_but_scored_as_target():
    df = _make_manual_df_with_hub_and_self_loop()
    graph, _, _, _ = build_causal_multigraph(df)

    # NO self-loops anywhere in message-passing graph
    assert (graph.mp_src != graph.mp_dst).all()
    assert 51 not in set(graph.mp_orig_tx_id.tolist())

    # Target self-loop IS retained for scoring
    assert 51 in set(graph.target_tx_id.tolist())


def test_super_hub_fanout_cap_prefers_most_recent():
    df = _make_manual_df_with_hub_and_self_loop()
    graph, _, _, _ = build_causal_multigraph(df)
    sampler = CausalTemporalSampler(graph)

    target_idx = int(np.flatnonzero(graph.target_tx_id == 51)[0])
    # Hub has 50 historical edges; cap hop-1 to 10 (hop-2 = 0)
    e_idxs, _, _, _ = sampler.sample_subgraph_for_target(target_idx, num_neighbors=(10, 0))
    assert len(e_idxs) == 10
    # Must be the 10 MOST RECENT historical tx_ids (40..49)
    assert set(graph.mp_orig_tx_id[e_idxs].tolist()) == set(range(40, 50))


def test_gnn_forward_backward_disjoint_and_fusion_no_nan(tmp_path):
    trans_csv, _ = generate_synthetic_aml(tmp_path, n_normal=250, seed=19)
    tx_df, _, _ = load_ibm_aml(trans_csv)
    tx_df = assign_temporal_split(tx_df)

    graph, _, _, _ = build_causal_multigraph(tx_df)
    sampler = CausalTemporalSampler(graph)

    # Pick targets spanning Train & Test timestamps inside ONE disjoint batch
    batch_indices = np.array([10, 50, len(graph.target_tx_id) - 5, len(graph.target_tx_id) - 2])
    batch = sampler.build_disjoint_batch(batch_indices, num_neighbors=(8, 4), device="cpu")

    for arch in ("gine", "sage"):
        model = DirectedMultigraphGNN(
            edge_dim=graph.target_edge_attr.shape[1] + 1,
            num_banks=graph.num_banks,
            hidden_dim=16,
            num_layers=2,
            dropout=0.1,
            arch=arch,
            use_bank_embedding=True,
            bank_embedding_dim=4,
        )
        logits = model(
            batch.node_bank_idx,
            batch.edge_index,
            batch.edge_attr,
            batch.target_src,
            batch.target_dst,
            batch.target_attr,
        )
        assert logits.shape == (len(batch_indices),)
        assert batch.edge_attr.shape[1] == graph.target_edge_attr.shape[1] + 1
        assert batch.target_attr.shape[1] == graph.target_edge_attr.shape[1] + 1
        assert (batch.edge_attr[:, -1] > 0.0).all(), "relative_time_delta must be strictly > 0 for causal MP edges!"
        assert (batch.target_attr[:, -1] == 0.0).all()
        assert torch.isfinite(logits).all()

        loss = torch.nn.BCEWithLogitsLoss()(logits, batch.target_y)
        loss.backward()
        assert torch.isfinite(loss)

    # Check prefer_monotonic selects Platt by default
    rng = np.random.default_rng(7)
    p_oof = rng.uniform(0.01, 0.99, 300)
    y_oof = (rng.random(300) < (p_oof ** 2)).astype(np.int8)
    p_val = rng.uniform(0.01, 0.99, 150)
    y_val = (rng.random(150) < (p_val ** 2)).astype(np.int8)
    cal = fit_and_select_calibrator(p_oof, y_oof, p_val, y_val, prefer_monotonic=True)
    assert cal.winner == "platt"
    assert cal.report["selection_policy"] == "prefer_monotonic_platt"

    # Check fusion runs cleanly without NaNs
    p_xgb = np.clip(y_val * 0.6 + rng.uniform(0.01, 0.3, len(y_val)), 1e-4, 1 - 1e-4)
    p_gnn = np.clip(y_val * 0.5 + rng.uniform(0.01, 0.3, len(y_val)), 1e-4, 1 - 1e-4)
    fusion_model, fusion_rep = fit_optional_fusion(p_xgb, p_gnn, y_val)
    assert np.isfinite(fusion_rep["val_pr_auc"]["fusion"])
    assert "keep_fusion" in fusion_rep


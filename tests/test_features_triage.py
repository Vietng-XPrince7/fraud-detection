"""Unit tests for Mốc 2: FX converter, causal past entity features, calibration, and Priority Triage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.ibm_aml_loader import load_ibm_aml
from src.data.synthetic_mini import generate_synthetic_aml
from src.data.temporal_split import SPLIT_TRAIN, assign_temporal_split
from src.features.fx_converter import FXConverter
from src.features.past_entity_features import compute_past_entity_features, fit_categorical_vocabs
from src.models.calibrate_fusion import fit_and_select_calibrator
from src.triage.capacity_eval import evaluate_triage_budget
from src.triage.priority_ranker import RANKING_FORMULAS, compute_priority_score, select_daily_top_k


def test_fx_converter_fits_only_on_train_and_handles_extremes():
    train_df = pd.DataFrame({
        "payment_currency": ["US Dollar", "US Dollar", "Euro"],
        "receiving_currency": ["Euro", "Euro", "Bitcoin"],
        "amount_paid": [110.0, 108.0, 50000.0],
        "amount_received": [100.0, 100.0, 1.0],
    })
    fx = FXConverter(base_currency="US Dollar").fit(train_df)
    assert fx.rates_to_usd_["US Dollar"] == 1.0
    assert fx.rates_to_usd_["Euro"] == pytest.approx(1.09, rel=1e-6)
    assert fx.rates_to_usd_["Bitcoin"] == pytest.approx(54500.0, rel=1e-6)

    # Mutating test/val prices does NOT change fitted rates
    rates_before = dict(fx.rates_to_usd_)
    extreme_df = pd.DataFrame({
        "payment_currency": ["US Dollar", "US Dollar", "Euro"],
        "receiving_currency": ["US Dollar", "US Dollar", "US Dollar"],
        "amount_paid": [1e-6, 1.04630236329348e12, 999999.0],
        "amount_received": [1e-6, 1.04630236329348e12, 1.0],
    })
    feats = fx.transform_amounts(extreme_df)
    assert fx.rates_to_usd_ == rates_before
    assert np.all(np.isfinite(feats["amount_paid_usd"]))
    assert np.all(np.isfinite(feats["log1p_amount_paid_usd"]))
    assert feats["amount_paid_usd"][1] == pytest.approx(1.04630236329348e12, rel=1e-12)


def test_past_entity_features_strict_causality_and_same_minute_isolation(tmp_path):
    """
    Mutating transactions at the SAME minute (t == t*) or in the FUTURE (t > t*)
    must NOT alter ANY feature of a target transaction at t*.
    """
    trans_csv, _ = generate_synthetic_aml(tmp_path, n_normal=300, seed=11)
    tx_df, _, _ = load_ibm_aml(trans_csv)
    tx_df = assign_temporal_split(tx_df)

    train_df = tx_df.loc[tx_df["split"] == SPLIT_TRAIN]
    fx = FXConverter().fit(train_df)
    vocabs = fit_categorical_vocabs(train_df)

    base_feats, _ = compute_past_entity_features(tx_df, fx, vocabs)

    # Pick a target timestamp t* near the middle where transactions exist
    mid_idx = len(tx_df) // 2
    t_star = int(tx_df.loc[mid_idx, "ts_epoch"])
    target_mask = (tx_df["ts_epoch"] == t_star).to_numpy()
    target_idx = int(np.flatnonzero(target_mask)[0])
    target_from = int(tx_df.loc[target_idx, "from_node_id"])
    target_to = int(tx_df.loc[target_idx, "to_node_id"])

    # Create a mutated copy injecting extreme transactions at SAME minute (t == t*) and FUTURE (t > t*)
    mut_df = tx_df.copy()
    extra_rows = []
    for offset, amt in [(0, 99_999_999.0), (60, 88_888_888.0), (3600, 77_777_777.0)]:
        row = tx_df.iloc[target_idx].copy()
        row["tx_id"] = int(tx_df["tx_id"].max()) + 10 + offset
        row["tx_seq"] = int(tx_df["tx_seq"].max()) + 10 + offset
        row["ts_epoch"] = t_star + offset
        row["from_node_id"] = target_from
        row["to_node_id"] = target_to
        row["amount_paid"] = amt
        row["amount_received"] = amt
        extra_rows.append(row)

    mut_full = pd.concat([mut_df, pd.DataFrame(extra_rows)], ignore_index=True)
    mut_full = mut_full.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    mut_feats, _ = compute_past_entity_features(mut_full, fx, vocabs)

    # Locate original target row inside mut_full by tx_id
    orig_tx_id = int(tx_df.loc[target_idx, "tx_id"])
    new_pos = int(mut_full.index[mut_full["tx_id"] == orig_tx_id][0])

    np.testing.assert_allclose(
        base_feats.iloc[target_idx].to_numpy(dtype=np.float64),
        mut_feats.iloc[new_pos].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_calibrator_selects_between_platt_and_isotonic():
    rng = np.random.default_rng(42)
    p_oof = rng.uniform(0.01, 0.99, 600)
    y_oof = (rng.random(600) < (p_oof ** 2)).astype(np.int8)
    p_val = rng.uniform(0.01, 0.99, 300)
    y_val = (rng.random(300) < (p_val ** 2)).astype(np.int8)

    res = fit_and_select_calibrator(p_oof, y_oof, p_val, y_val)
    assert res.winner in ("platt", "isotonic")
    p_cal = res.transform(p_val)
    assert p_cal.shape == p_val.shape
    assert np.all((p_cal >= 0.0) & (p_cal <= 1.0))


def test_priority_triage_formulas_and_daily_budget():
    df = pd.DataFrame({
        "tx_id": [1, 2, 3, 4],
        "ts_epoch": [1661990400, 1661990460, 1661990520, 1662076800],  # 3 on day 1, 1 on day 2
        "p_cal": [0.9, 0.5, 0.2, 0.8],
        "amount_paid_usd": [10.0, 1000.0, 10000.0, 500.0],
        "is_laundering": [1, 1, 0, 1],
    })

    for formula in RANKING_FORMULAS:
        scores = compute_priority_score(df["p_cal"], df["amount_paid_usd"], formula=formula)
        assert len(scores) == 4
        assert np.all(np.isfinite(scores))

    # Formula 'prob' picks tx_id=1 on day 1; 'prob_x_amount' picks tx_id=3 on day 1 (2000 > 500 > 9)
    r_prob = select_daily_top_k(df, daily_k=1, formula="prob")
    assert "priority_score" in r_prob.columns
    assert "expected_loss" not in r_prob.columns
    assert set(r_prob.loc[r_prob["is_alert"] == 1, "tx_id"].tolist()) == {1, 4}

    r_amt = select_daily_top_k(df, daily_k=1, formula="prob_x_amount")
    assert set(r_amt.loc[r_amt["is_alert"] == 1, "tx_id"].tolist()) == {3, 4}

    ev = evaluate_triage_budget(df, daily_k=1, formula="prob", c_review_usd=25.0)
    assert ev["total_reviewed"] == 2
    assert ev["tp"] == 2
    assert ev["precision_at_k"] == pytest.approx(1.0)
    assert ev["tx_recall_at_k"] == pytest.approx(2.0 / 3.0)
    assert ev["review_cost_per_true_alert"] == pytest.approx(25.0)


"""Unit tests for Mốc 1: window filtering, strict causality, temporal split, and patterns parser."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from modal_jobs.prepare_volume import run_etl
from src.config import IBM_AML_TYPOLOGIES, UNPATTERNED_TYPOLOGY, load_config
from src.data.ibm_aml_loader import filter_causal_edges, load_ibm_aml
from src.data.patterns_parser import (
    extract_typology_name,
    match_patterns_to_transactions,
    parse_patterns_file,
)
from src.data.synthetic_mini import generate_synthetic_aml
from src.data.temporal_split import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, assign_temporal_split


@pytest.fixture(scope="module")
def synth_bundle(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("aml_smoke")
    trans_csv, patterns_txt = generate_synthetic_aml(tmp_dir, n_normal=800, seed=7)
    return tmp_dir, trans_csv, patterns_txt


def test_config_uses_real_8_ibm_typologies():
    cfg = load_config("configs/v2_aml.yaml")
    smoke_cfg = load_config("configs/smoke_test.yaml")
    expected = {
        "FAN-OUT",
        "FAN-IN",
        "CYCLE",
        "SCATTER-GATHER",
        "GATHER-SCATTER",
        "BIPARTITE",
        "STACK",
        "RANDOM",
    }
    assert set(IBM_AML_TYPOLOGIES) == expected
    assert set(cfg.data.typologies) == expected
    assert set(smoke_cfg.data.typologies) == expected
    assert "U-SHAPE" not in cfg.data.typologies
    assert cfg.data.unpatterned_label == UNPATTERNED_TYPOLOGY


def test_window_filter_logs_before_and_after_stats(synth_bundle):
    _, trans_csv, _ = synth_bundle
    tx_df, vocab_df, stats = load_ibm_aml(trans_csv)

    assert stats["before_window"]["n_rows"] == 4
    assert stats["before_window"]["n_laundering"] == 2
    assert stats["after_window"]["n_rows"] == 5
    assert stats["after_window"]["n_laundering"] == 3
    assert stats["excluded_total"]["n_rows"] == stats["before_window"]["n_rows"] + stats["after_window"]["n_rows"]
    assert stats["total_raw"]["n_rows"] == stats["retained"]["n_rows"] + stats["excluded_total"]["n_rows"]
    assert stats["retained"]["n_rows"] == len(tx_df)

    # All retained rows lie strictly inside the 10-day window
    assert (tx_df["ts_epoch"] >= stats["main_window_start_epoch"]).all()
    assert (tx_df["ts_epoch"] <= stats["main_window_end_epoch"]).all()

    # Monotonic tx_seq and unique tx_id / node_id
    assert tx_df["tx_seq"].is_monotonic_increasing
    assert tx_df["tx_seq"].is_unique
    assert tx_df["tx_id"].is_unique
    assert len(vocab_df) > 0
    assert vocab_df["node_id"].is_unique


def test_temporal_split_strictly_disjoint(synth_bundle):
    _, trans_csv, _ = synth_bundle
    tx_df, _, _ = load_ibm_aml(trans_csv)
    split_df = assign_temporal_split(tx_df, 0.60, 0.20, 0.20)

    tr = split_df.loc[split_df["split"] == SPLIT_TRAIN]
    va = split_df.loc[split_df["split"] == SPLIT_VAL]
    te = split_df.loc[split_df["split"] == SPLIT_TEST]

    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr["ts_epoch"].max() < va["ts_epoch"].min()
    assert va["ts_epoch"].max() < te["ts_epoch"].min()
    assert tr["tx_seq"].max() < va["tx_seq"].min()
    assert va["tx_seq"].max() < te["tx_seq"].min()


def test_strict_causal_filter_excludes_same_minute(synth_bundle):
    _, trans_csv, _ = synth_bundle
    tx_df, _, _ = load_ibm_aml(trans_csv)

    # Pick the second duplicate DUPA01 -> DUPB01 row (same timestamp as the first copy!)
    dups = tx_df.loc[(tx_df["from_account"] == "DUPA01") & (tx_df["to_account"] == "DUPB01")].sort_values("tx_seq")
    assert len(dups) == 2
    assert dups.iloc[0]["ts_epoch"] == dups.iloc[1]["ts_epoch"]

    target = dups.iloc[1]
    subgraph = filter_causal_edges(tx_df, int(target["ts_epoch"]), int(target["tx_seq"]))
    assert len(subgraph) > 0
    assert int(subgraph["tx_seq"].max()) < int(target["tx_seq"])
    assert int(subgraph["ts_epoch"].max()) < int(target["ts_epoch"])
    # Ensure the earlier same-minute duplicate is NOT included in causal context
    assert int(dups.iloc[0]["tx_id"]) not in set(subgraph["tx_id"].tolist())


def test_extract_typology_name_strips_suffix():
    assert extract_typology_name("CYCLE: Max 12 hops") == "CYCLE"
    assert extract_typology_name("fan-out: Max 4-degree") == "FAN-OUT"
    assert extract_typology_name("BIPARTITE") == "BIPARTITE"
    assert extract_typology_name("scatter-gather : test") == "SCATTER-GATHER"


def test_fault_tolerant_parser_edge_cases(tmp_path: Path):
    p_file = tmp_path / "edge_patterns.txt"
    p_file.write_text(
        "\n".join([
            "2022/09/01 00:01,001,ORPHAN,002,DEST,10,US Dollar,10,US Dollar,Wire,1",
            "BEGIN LAUNDERING ATTEMPT - CYCLE: Max 12 hops",
            "2022/09/01 01:00,001,A,002,B,100.00,US Dollar,100.00,US Dollar,Wire,1",
            "bad,malformed,line",
            "",  # Blank line closes block
            "BEGIN LAUNDERING ATTEMPT - BIPARTITE: 2x2",
            "2022/09/01 02:00,001,C,002,D,200.00,US Dollar,200.00,US Dollar,ACH,1",
            # Missing END before next BEGIN
            "BEGIN LAUNDERING ATTEMPT - RANDOM",
            "2022/09/01 03:00,001,E,002,F,300.00,US Dollar,300.00,US Dollar,Cash,1",
            # Missing END at EOF
        ]),
        encoding="utf-8",
    )
    blocks, stats = parse_patterns_file(p_file)
    assert len(blocks) == 3
    assert [b.typology for b in blocks] == ["CYCLE", "BIPARTITE", "RANDOM"]
    assert stats["malformed_lines"] == 1
    assert stats["orphan_lines"] == 1


def test_fifo_matching_multilabel_and_unpatterned(synth_bundle):
    _, trans_csv, patterns_txt = synth_bundle
    tx_df, _, _ = load_ibm_aml(trans_csv)
    tx_df = assign_temporal_split(tx_df)

    blocks, _ = parse_patterns_file(patterns_txt)
    bridge_df, labels_eval_df, match_stats = match_patterns_to_transactions(blocks, tx_df)

    # All 8 real typologies matched + UNPATTERNED present; no U-SHAPE
    present_typs = set(match_stats["primary_typology_counts"].keys())
    assert set(IBM_AML_TYPOLOGIES).issubset(present_typs)
    assert UNPATTERNED_TYPOLOGY in present_typs
    assert "U-SHAPE" not in present_typs

    # Exact reconciliation of ALL is_laundering == 1 rows
    assert match_stats["reconciliation_exact"] is True
    assert match_stats["reconciled_primary_total"] == int((tx_df["is_laundering"] == 1).sum())
    assert match_stats["n_unpatterned_laundering_txs"] > 0

    # FIFO duplicate test: pattern "FAN-OUT: Duplicate same-minute test" claims 2 distinct tx_ids
    dup_block = next(b for b in blocks if "Duplicate same-minute" in b.raw_header)
    dup_tx_ids = bridge_df.loc[bridge_df["pattern_id"] == dup_block.pattern_id, "tx_id"].tolist()
    assert len(dup_tx_ids) == 2
    assert len(set(dup_tx_ids)) == 2, "Identical same-minute lines must consume distinct tx_ids via FIFO!"

    # Multi-label bridge test: overlapping pattern attaches second pattern_id cleanly
    overlap_block = next(b for b in blocks if "Overlap multi-label" in b.raw_header)
    overlap_tx_ids = set(bridge_df.loc[bridge_df["pattern_id"] == overlap_block.pattern_id, "tx_id"].tolist())
    assert len(overlap_tx_ids.intersection(set(dup_tx_ids))) == 1
    assert match_stats["n_multilabel_laundering_txs"] >= 1


def test_prepare_volume_run_etl_smoke(synth_bundle, tmp_path: Path):
    _, trans_csv, patterns_txt = synth_bundle
    out_dir = tmp_path / "etl_out"
    summary = run_etl(
        config_path="configs/smoke_test.yaml",
        output_dir_override=out_dir,
        trans_csv_override=trans_csv,
        patterns_txt_override=patterns_txt,
    )
    assert summary["pattern_match_stats"]["reconciliation_exact"] is True

    expected_files = [
        "transactions.parquet",
        "node_vocab.parquet",
        "pattern_tx_bridge.parquet",
        "pattern_labels_eval.parquet",
        "window_filter_stats.json",
        "split_summary.json",
        "pattern_match_stats.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    tx_loaded = pd.read_parquet(out_dir / "transactions.parquet")
    assert "typology" not in tx_loaded.columns
    assert "pattern_id" not in tx_loaded.columns

    win_stats = json.loads((out_dir / "window_filter_stats.json").read_text(encoding="utf-8"))
    assert win_stats["before_window"]["n_rows"] == 4
    assert win_stats["after_window"]["n_rows"] == 5


def test_zero_padding_and_float64_precision_and_tier2_fallback(tmp_path: Path):
    """
    Regression tests from Mốc 1.5 audit:
    1. Leading-zero bank IDs in Patterns.txt ('021174', '00220') match stripped CSV IDs ('21174', '220').
    2. 9-digit amount 5738987.96 (which drifts under float32!) matches EXACTLY.
    3. >2-decimal Bitcoin amount 0.004215 matches EXACTLY.
    4. Tier-2 fallback matches even if a pattern line references an is_laundering == 0 row.
    """
    csv_path = tmp_path / "HI-Small_Trans.csv"
    csv_path.write_text(
        "\n".join([
            "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering",
            "2022/09/01 09:56,21174,808939E80,220,8007A5B70,5738987.96,US Dollar,5738987.96,US Dollar,ACH,1",
            "2022/09/02 10:00,12,80062E240,1,8000E7320,0.004215,Bitcoin,0.004215,Bitcoin,Bitcoin,1",
            "2022/09/03 11:00,5,8001727E0,20,8009963E0,123.45,Euro,123.45,Euro,Wire,0",
        ]),
        encoding="utf-8",
    )
    pat_path = tmp_path / "HI-Small_Patterns.txt"
    pat_path.write_text(
        "\n".join([
            "BEGIN LAUNDERING ATTEMPT - FAN-OUT: Max 16-degree Fan-Out",
            "2022/09/01 09:56,021174,808939E80,00220,8007A5B70,5738987.96,US Dollar,5738987.96,US Dollar,ACH,1",
            "2022/09/02 10:00,012,80062E240,001,8000E7320,0.004215,Bitcoin,0.004215,Bitcoin,Bitcoin,1",
            "2022/09/03 11:00,005,8001727E0,020,8009963E0,123.45,Euro,123.45,Euro,Wire,0",
            "END LAUNDERING ATTEMPT - FAN-OUT",
        ]),
        encoding="utf-8",
    )

    tx_df, _, _ = load_ibm_aml(csv_path)
    assert str(tx_df["amount_paid"].dtype) == "float64"
    assert tx_df.loc[0, "from_bank"] == "21174"
    assert tx_df.loc[0, "to_bank"] == "220"
    assert tx_df.loc[0, "amount_paid"] == 5738987.96

    blocks, _ = parse_patterns_file(pat_path)
    bridge_df, labels_eval_df, match_stats = match_patterns_to_transactions(blocks, tx_df)

    assert match_stats["matched_pattern_lines"] == 3
    assert match_stats["unmatched_pattern_lines"] == 0
    assert match_stats["tier1_laundering_candidates"] == 2
    assert match_stats["tier2_fallback_candidates"] == 1
    assert match_stats["n_patterned_but_non_laundering_txs"] == 1
    assert len(bridge_df) == 3
    assert match_stats["reconciliation_exact"] is True



"""
ETL Job: Load IBM AML HI-Small, filter outside main 10-day window, assign monotonic tx_seq,
perform strict 60/20/20 temporal split, parse Patterns.txt [EVAL ONLY] with FIFO matching
and UNPATTERNED fallback, and write compressed Parquet + JSON audit artifacts.

Local smoke test:
    python -m modal_jobs.prepare_volume --smoke-test --config configs/smoke_test.yaml

Modal CPU job (once HI-Small files are on the Modal Volume):
    modal run modal_jobs/prepare_volume.py --config configs/v2_aml.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

from src.config import load_config
from src.data.ibm_aml_loader import load_ibm_aml
from src.data.patterns_parser import match_patterns_to_transactions, parse_patterns_file
from src.data.temporal_split import assign_temporal_split, split_summary

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_etl(
    config_path: str | Path,
    output_dir_override: str | Path | None = None,
    trans_csv_override: str | Path | None = None,
    patterns_txt_override: str | Path | None = None,
) -> Dict[str, Any]:
    """Execute full deterministic ETL locally or inside Modal CPU container."""
    cfg = load_config(config_path)

    trans_csv = Path(trans_csv_override) if trans_csv_override else Path(cfg.data.trans_csv)
    patterns_txt = Path(patterns_txt_override) if patterns_txt_override else Path(cfg.data.patterns_txt)
    out_dir = Path(output_dir_override) if output_dir_override else Path(cfg.data.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load, filter 10-day window (logging before/after stats), sort & assign tx_seq
    tx_df, node_vocab_df, window_stats = load_ibm_aml(
        trans_csv=trans_csv,
        main_window_start=cfg.data.main_window_start,
        main_window_end=cfg.data.main_window_end,
        timestamp_format=cfg.data.timestamp_format,
    )

    # 2) Strict chronological split snapped to timestamp boundaries
    tx_df = assign_temporal_split(
        tx_df,
        train_frac=cfg.split.train_frac,
        val_frac=cfg.split.val_frac,
        test_frac=cfg.split.test_frac,
    )
    split_stats = split_summary(tx_df)

    # 3) Save core model inputs (NO pattern labels included!)
    tx_path = out_dir / "transactions.parquet"
    vocab_path = out_dir / "node_vocab.parquet"
    tx_df.to_parquet(tx_path, index=False, compression="snappy")
    node_vocab_df.to_parquet(vocab_path, index=False, compression="snappy")

    # 4) Parse & FIFO-match Patterns.txt strictly for EVAL ONLY
    blocks, parse_stats = parse_patterns_file(patterns_txt)
    bridge_df, labels_eval_df, match_stats = match_patterns_to_transactions(
        blocks=blocks,
        tx_df=tx_df,
        timestamp_format=cfg.data.timestamp_format,
        unpatterned_label=cfg.data.unpatterned_label,
        known_typologies=tuple(cfg.data.typologies),
    )

    bridge_path = out_dir / "pattern_tx_bridge.parquet"
    labels_path = out_dir / "pattern_labels_eval.parquet"
    bridge_df.to_parquet(bridge_path, index=False, compression="snappy")
    labels_eval_df.to_parquet(labels_path, index=False, compression="snappy")

    # 5) Save JSON audit reports
    _write_json(out_dir / "window_filter_stats.json", window_stats)
    _write_json(out_dir / "split_summary.json", split_stats)
    pattern_report = {**parse_stats, **match_stats}
    _write_json(out_dir / "pattern_match_stats.json", pattern_report)

    summary = {
        "output_dir": str(out_dir),
        "n_transactions": int(len(tx_df)),
        "n_nodes": int(len(node_vocab_df)),
        "window_filter_stats": window_stats,
        "split_summary": split_stats,
        "pattern_match_stats": pattern_report,
    }
    return summary


def _run_modal_job(config_path: str) -> Dict[str, Any]:
    """Run ETL on Modal CPU with persistent Volume (invoked only when --smoke-test is not set)."""
    from modal_jobs.common import VOLUME_MOUNT, get_base_image, get_volume, require_modal

    modal = require_modal()
    cfg = load_config(config_path)
    app = modal.App("aml-v2-prepare-volume")
    vol = get_volume(cfg.modal.volume_name)
    image = get_base_image()

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: vol},
        cpu=4,
        memory=16384,
        timeout=cfg.modal.etl_timeout_sec,
    )
    def prepare_remote(cfg_path: str) -> Dict[str, Any]:
        import sys
        sys.path.insert(0, "/root")
        vol_root = Path(VOLUME_MOUNT)
        result = run_etl(
            config_path=f"/root/{cfg_path}",
            output_dir_override=vol_root / "processed",
            trans_csv_override=vol_root / "raw" / "HI-Small_Trans.csv",
            patterns_txt_override=vol_root / "raw" / "HI-Small_Patterns.txt",
        )
        vol.commit()
        return result

    with app.run():
        return prepare_remote.remote(config_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prepare IBM AML HI-Small Parquet volume.")
    parser.add_argument("--config", default="configs/smoke_test.yaml", help="YAML config path")
    parser.add_argument("--smoke-test", action="store_true", help="Run locally without Modal")
    parser.add_argument("--out", default=None, help="Optional output directory override")
    args = parser.parse_args()

    if args.smoke_test:
        summary = run_etl(args.config, output_dir_override=args.out)
        print(f"[prepare_volume] Smoke ETL complete -> {summary['output_dir']}")
        print(f"  transactions={summary['n_transactions']} | nodes={summary['n_nodes']}")
        print(f"  before_window={summary['window_filter_stats']['before_window']}")
        print(f"  after_window={summary['window_filter_stats']['after_window']}")
        print(f"  retained={summary['window_filter_stats']['retained']}")
        print(f"  reconciliation_exact={summary['pattern_match_stats']['reconciliation_exact']}")
        print(f"  primary_typology_counts={summary['pattern_match_stats']['primary_typology_counts']}")
    else:
        summary = _run_modal_job(args.config)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


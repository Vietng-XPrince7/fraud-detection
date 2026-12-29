"""
Modal L4 GPU runner for Mốc 3.5 — Directed Multigraph GNN + Platt + Fusion on real HI-Small.

Usage:
    modal volume create aml-v2-vol
    modal volume put aml-v2-vol data/processed/hi_small_check/transactions.parquet processed/transactions.parquet
    modal volume put aml-v2-vol data/processed/hi_small_check/pattern_labels_eval.parquet processed/pattern_labels_eval.parquet
    modal volume put aml-v2-vol data/processed/hi_small_xgb/xgb_preds_val.parquet artifacts/xgb/xgb_preds_val.parquet
    modal volume put aml-v2-vol data/processed/hi_small_xgb/xgb_preds_test.parquet artifacts/xgb/xgb_preds_test.parquet
    modal run modal_jobs/run_m3_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

VOLUME_NAME = "aml-v2-vol"
VOLUME_MOUNT = "/vol/aml_v2"

app = modal.App("aml-v2-m3-gnn-real")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy",
        "pandas>=2.2",
        "pyarrow>=15",
        "PyYAML>=6.0",
        "pydantic>=2.7",
        "scikit-learn>=1.3",
        "joblib",
        "torch>=2.2,<2.10",
        "torch-geometric>=2.5,<2.9",
    )
    .add_local_dir("src", remote_path="/root/src")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("modal_jobs", remote_path="/root/modal_jobs")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=32768,
    volumes={VOLUME_MOUNT: vol},
    timeout=3600,
)
def train_gnn_real(config_path: str = "/root/configs/v2_aml.yaml") -> dict:
    import sys

    sys.path.insert(0, "/root")
    from src.config import load_config
    from modal_jobs.train_gnn import run_gnn_pipeline

    # Force wandb disabled inside this standalone Modal run (no secret required)
    cfg = load_config(config_path)
    cfg.wandb.enabled = False
    cfg.wandb.mode = "disabled"
    tmp_cfg = Path("/tmp/v2_aml_nowb.yaml")
    import yaml

    tmp_cfg.write_text(yaml.safe_dump(cfg.model_dump()), encoding="utf-8")

    vol_root = Path(VOLUME_MOUNT)
    res = run_gnn_pipeline(
        config_path=tmp_cfg,
        data_dir_override=vol_root / "processed",
        xgb_dir_override=vol_root / "artifacts" / "xgb",
        out_dir_override=vol_root / "artifacts" / "gnn",
        device_str="cuda",
    )
    vol.commit()
    return res


@app.local_entrypoint()
def main() -> None:
    res = train_gnn_real.remote()
    out_dir = Path("reports/v2/m3_gnn_real")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gnn_report.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if res.get("comparison"):
        (out_dir / "comparison_report.json").write_text(
            json.dumps(res["comparison"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"[M3.5] DONE in {res['elapsed_sec']}s on {res['device']}")
    print("  Test metrics (GNN):", res["test_metrics"])
    if res.get("fusion"):
        print("  Fusion:", res["fusion"])
    if res.get("comparison"):
        print("  Comparison Test PR-AUC:", {
            m: d["overall"]["pr_auc"] for m, d in res["comparison"]["models"].items()
        })


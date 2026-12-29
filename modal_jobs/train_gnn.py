"""
Branch B Training Job: Directed Multigraph GNN + Platt Calibration + Optional Fusion
+ Fair 1-to-1 comparison report (XGBoost vs GNN vs Fusion) across 8 typologies,
non-ACH slice, and Priority Triage.

Local CPU smoke test:
    python -m modal_jobs.train_gnn --smoke-test --config configs/smoke_test.yaml

Modal L4 GPU job (Mốc 3.5):
    modal run modal_jobs/train_gnn.py --config configs/v2_aml.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from src.config import load_config
from src.data.temporal_split import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL
from src.evaluation.compare_models import build_model_comparison_report
from src.evaluation.metrics import compute_detection_metrics
from src.graph.graph_builder import CausalMultigraph, build_causal_multigraph
from src.graph.temporal_sampler import CausalTemporalSampler
from src.models.calibrate_fusion import (
    fit_and_select_calibrator,
    fit_optional_fusion,
    safe_logit,
)
from src.models.gnn_aml import DirectedMultigraphGNN
from src.utils.wandb_logger import SafeWandbLogger

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _predict_indices(
    model: DirectedMultigraphGNN,
    sampler: CausalTemporalSampler,
    indices: np.ndarray,
    batch_size: int,
    num_neighbors: Tuple[int, ...],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs = np.zeros(len(indices), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = sampler.build_disjoint_batch(batch_idx, num_neighbors=num_neighbors, device=device)
            logits = model(
                batch.node_bank_idx,
                batch.edge_index,
                batch.edge_attr,
                batch.target_src,
                batch.target_dst,
                batch.target_attr,
            )
            probs[start : start + len(batch_idx)] = torch.sigmoid(logits).cpu().numpy()
    return probs


def _build_balanced_epoch_indices(
    train_indices: np.ndarray,
    y_train: np.ndarray,
    rng: np.random.Generator,
    neg_to_pos_ratio: int = 10,
) -> np.ndarray:
    """
    Use all positive training edges plus a negative subsample (or all negatives when small)
    for fast, stable mini-batch GNN training under extreme class imbalance.
    """
    pos_idx = train_indices[y_train == 1]
    neg_idx = train_indices[y_train == 0]
    max_neg = min(len(neg_idx), max(len(pos_idx) * neg_to_pos_ratio, 256))
    if len(neg_idx) > max_neg:
        neg_sample = rng.choice(neg_idx, size=max_neg, replace=False)
    else:
        neg_sample = neg_idx
    combined = np.concatenate([pos_idx, neg_sample])
    rng.shuffle(combined)
    return combined


def _make_pred_df(graph: CausalMultigraph, indices: np.ndarray, tx_df: pd.DataFrame, p_raw: np.ndarray, p_cal: np.ndarray) -> pd.DataFrame:
    sub = tx_df.iloc[indices][["tx_id", "tx_seq", "ts_epoch", "timestamp_str", "payment_format", "is_laundering"]].copy()
    sub["amount_paid_usd"] = graph.target_amount_usd[indices]
    sub["p_raw"] = p_raw.astype(np.float64)
    sub["p_cal"] = p_cal.astype(np.float64)
    return sub.reset_index(drop=True)


def run_gnn_pipeline(
    config_path: str | Path,
    data_dir_override: str | Path | None = None,
    xgb_dir_override: str | Path | None = None,
    out_dir_override: str | Path | None = None,
    device_str: str = "cpu",
    max_pos_weight: float = 50.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    data_dir = Path(data_dir_override) if data_dir_override else Path(cfg.data.output_dir)
    xgb_dir = Path(xgb_dir_override) if xgb_dir_override else (data_dir / "xgb")
    out_dir = Path(out_dir_override) if out_dir_override else (data_dir / "gnn")
    out_dir.mkdir(parents=True, exist_ok=True)

    tx_df = pd.read_parquet(data_dir / "transactions.parquet")
    tx_df = tx_df.sort_values(["ts_epoch", "tx_seq"], kind="mergesort").reset_index(drop=True)
    labels_eval_path = data_dir / "pattern_labels_eval.parquet"
    labels_eval_df = pd.read_parquet(labels_eval_path) if labels_eval_path.exists() else pd.DataFrame()

    # Build Directed Multigraph (NO self-loops in MP; 100% targets retained)
    graph, fx, cat_vocabs, bank_vocab = build_causal_multigraph(
        tx_df, base_currency=cfg.features.base_currency
    )
    sampler = CausalTemporalSampler(graph)
    fx.save(out_dir / "fx_rates_train.json")
    _write_json(out_dir / "bank_vocab_train.json", bank_vocab)

    train_idx = np.flatnonzero(graph.target_split == SPLIT_TRAIN)
    val_idx = np.flatnonzero(graph.target_split == SPLIT_VAL)
    test_idx = np.flatnonzero(graph.target_split == SPLIT_TEST)
    y_train_all = graph.target_y[train_idx]
    y_val = graph.target_y[val_idx]
    y_test = graph.target_y[test_idx]

    # Reserve latest 25% of Train chronologically as temporal calibration split (leak-free vs Val/Test)
    cal_cut = int(len(train_idx) * 0.75)
    fit_idx = train_idx[:cal_cut]
    cal_idx = train_idx[cal_cut:]
    y_fit = graph.target_y[fit_idx]
    y_cal = graph.target_y[cal_idx]
    if y_cal.sum() == 0 or y_fit.sum() == 0:
        fit_idx = train_idx
        cal_idx = train_idx
        y_fit = y_train_all
        y_cal = y_train_all

    # Instantiate Directed Multigraph GNN (+1 for relative_time_delta appended by sampler)
    edge_dim_full = graph.target_edge_attr.shape[1] + 1
    model = DirectedMultigraphGNN(
        edge_dim=edge_dim_full,
        num_banks=graph.num_banks,
        hidden_dim=cfg.gnn.hidden_dim,
        num_layers=cfg.gnn.num_layers,
        dropout=cfg.gnn.dropout,
        arch=cfg.gnn.arch,
        use_bank_embedding=cfg.gnn.use_bank_embedding,
        bank_embedding_dim=cfg.gnn.bank_embedding_dim,
    ).to(device)

    pos_cnt = max(1, int(y_fit.sum()))
    neg_cnt = int(len(y_fit) - pos_cnt)
    spw = min(float(neg_cnt / pos_cnt), max_pos_weight)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([spw], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.gnn.lr, weight_decay=1e-4)

    num_neighbors = tuple(int(k) for k in cfg.gnn.num_neighbors)
    best_val_pr = -1.0
    best_state = None
    history = []

    # Use fixed deterministic Val monitor subset during epochs (if Val is huge) for 20x faster training;
    # ALWAYS score 100% of Val and Test at the end with the best checkpoint for exact 1-to-1 comparison!
    if len(val_idx) > 60_000:
        val_pos = val_idx[y_val == 1]
        val_neg = val_idx[y_val == 0]
        val_neg_sub = rng.choice(val_neg, size=50_000, replace=False)
        val_mon_idx = np.sort(np.concatenate([val_pos, val_neg_sub]))
        y_val_mon = graph.target_y[val_mon_idx]
        logger.info("[train_gnn] Using Val monitor subset of %d rows (%d pos) per epoch; full %d Val scored at end.",
                    len(val_mon_idx), int(y_val_mon.sum()), len(val_idx))
    else:
        val_mon_idx = val_idx
        y_val_mon = y_val

    for epoch in range(1, cfg.gnn.epochs + 1):
        model.train()
        ep_indices = _build_balanced_epoch_indices(fit_idx, y_fit, rng, neg_to_pos_ratio=20)
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, len(ep_indices), cfg.gnn.batch_size):
            batch_idx = ep_indices[start : start + cfg.gnn.batch_size]
            batch = sampler.build_disjoint_batch(batch_idx, num_neighbors=num_neighbors, device=device)
            optimizer.zero_grad()
            logits = model(
                batch.node_bank_idx,
                batch.edge_index,
                batch.edge_attr,
                batch.target_src,
                batch.target_dst,
                batch.target_attr,
            )
            loss = criterion(logits, batch.target_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1

        p_val_ep = _predict_indices(model, sampler, val_mon_idx, cfg.gnn.batch_size, num_neighbors, device)
        val_pr = float(average_precision_score(y_val_mon, p_val_ep)) if y_val_mon.sum() > 0 else 0.0
        avg_loss = ep_loss / max(1, n_steps)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 6), "val_pr_auc": round(val_pr, 6)})
        logger.info("[train_gnn] Epoch %d/%d | loss=%.4f | val_pr_auc=%.4f", epoch, cfg.gnn.epochs, avg_loss, val_pr)

        if val_pr >= best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "edge_dim": edge_dim_full,
            "num_banks": graph.num_banks,
            "gnn_config": cfg.gnn.model_dump(),
        },
        out_dir / "gnn_model.pt",
    )

    # Predict on temporal calibration slice (Train tail), Val, and Test (all rows including self-loops!)
    p_cal_oof_raw = _predict_indices(model, sampler, cal_idx, cfg.gnn.batch_size, num_neighbors, device)
    p_val_raw = _predict_indices(model, sampler, val_idx, cfg.gnn.batch_size, num_neighbors, device)
    p_test_raw = _predict_indices(model, sampler, test_idx, cfg.gnn.batch_size, num_neighbors, device)

    # Platt Calibration (default prefer_monotonic=True locked after Mốc 2.5!)
    cal_result = fit_and_select_calibrator(p_cal_oof_raw, y_cal, p_val_raw, y_val, prefer_monotonic=True)
    joblib.dump(cal_result, out_dir / "gnn_calibrator.joblib")
    p_val_cal = cal_result.transform(p_val_raw)
    p_test_cal = cal_result.transform(p_test_raw)

    gnn_val_df = _make_pred_df(graph, val_idx, tx_df, p_val_raw, p_val_cal)
    gnn_test_df = _make_pred_df(graph, test_idx, tx_df, p_test_raw, p_test_cal)
    gnn_val_df.to_parquet(out_dir / "gnn_preds_val.parquet", index=False)
    gnn_test_df.to_parquet(out_dir / "gnn_preds_test.parquet", index=False)

    # Optional Fusion + Fair 1-to-1 Comparison with XGBoost (if XGB artifacts exist)
    fusion_report: Dict[str, Any] = {}
    comparison_report: Dict[str, Any] = {}
    xgb_val_path = xgb_dir / "xgb_preds_val.parquet"
    xgb_test_path = xgb_dir / "xgb_preds_test.parquet"

    if xgb_val_path.exists() and xgb_test_path.exists():
        xgb_val_df = pd.read_parquet(xgb_val_path).sort_values("tx_id", kind="mergesort").reset_index(drop=True)
        xgb_test_df = pd.read_parquet(xgb_test_path).sort_values("tx_id", kind="mergesort").reset_index(drop=True)
        gv = gnn_val_df.sort_values("tx_id", kind="mergesort").reset_index(drop=True)
        gt = gnn_test_df.sort_values("tx_id", kind="mergesort").reset_index(drop=True)

        assert (xgb_val_df["tx_id"].to_numpy() == gv["tx_id"].to_numpy()).all(), "XGB/GNN Val tx_id mismatch!"
        assert (xgb_test_df["tx_id"].to_numpy() == gt["tx_id"].to_numpy()).all(), "XGB/GNN Test tx_id mismatch!"

        # Fit 2-param Logistic Regression fusion strictly on Val (NEVER Test!)
        fusion_model, fusion_report = fit_optional_fusion(
            xgb_val_df["p_cal"].to_numpy(),
            gv["p_cal"].to_numpy(),
            gv["is_laundering"].to_numpy(),
        )
        joblib.dump(fusion_model, out_dir / "fusion_lr.joblib")

        X_fus_test = np.column_stack([
            safe_logit(xgb_test_df["p_cal"].to_numpy()),
            safe_logit(gt["p_cal"].to_numpy()),
        ])
        p_fus_test = fusion_model.predict_proba(X_fus_test)[:, 1]
        fus_test_df = gt[["tx_id", "tx_seq", "ts_epoch", "timestamp_str", "payment_format", "is_laundering", "amount_paid_usd"]].copy()
        fus_test_df["p_raw"] = p_fus_test
        fus_test_df["p_cal"] = p_fus_test
        fus_test_df.to_parquet(out_dir / "fusion_preds_test.parquet", index=False)

        comparison_report = build_model_comparison_report(
            model_preds={
                "xgboost": xgb_test_df,
                "gnn": gt,
                "fusion": fus_test_df,
            },
            labels_eval_df=labels_eval_df,
            daily_budgets=cfg.triage.daily_budgets,
            c_review_usd=cfg.triage.c_review_usd,
            n_boot=200,
            seed=cfg.seed,
            typologies=cfg.data.typologies,
            unpatterned_label=cfg.data.unpatterned_label,
        )
        _write_json(out_dir / "comparison_report.json", comparison_report)
    else:
        logger.warning("[train_gnn] XGBoost predictions not found at %s; skipping Fusion/Comparison.", xgb_dir)

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(device),
        "elapsed_sec": elapsed,
        "graph_stats": {
            "num_nodes": graph.num_nodes,
            "num_banks_train_plus_unk": graph.num_banks,
            "num_target_edges_total": int(len(graph.target_tx_id)),
            "num_mp_edges_directed_no_sl": int(len(graph.mp_orig_tx_id)),
            "num_self_loops_excluded_from_mp": int((graph.target_src == graph.target_dst).sum()),
            "pos_weight_capped": round(spw, 4),
        },
        "history": history,
        "calibration": cal_result.report,
        "val_metrics": compute_detection_metrics(y_val, p_val_cal, n_boot=100, seed=cfg.seed),
        "test_metrics": compute_detection_metrics(y_test, p_test_cal, n_boot=200, seed=cfg.seed),
        "fusion": fusion_report,
        "comparison": comparison_report,
    }
    _write_json(out_dir / "gnn_report.json", report)

    wb = SafeWandbLogger(
        enabled=cfg.wandb.enabled,
        project=cfg.wandb.project,
        run_name=f"{cfg.run_name}_gnn",
        mode=cfg.wandb.mode,
        config={"gnn": cfg.gnn.model_dump(), "triage": cfg.triage.model_dump()},
    )
    wb.log_metrics({
        "gnn/val_pr_auc": report["val_metrics"]["pr_auc"],
        "gnn/test_pr_auc": report["test_metrics"]["pr_auc"],
        "gnn/test_roc_auc": report["test_metrics"]["roc_auc"],
        "gnn/calibrator_winner": 1 if cal_result.winner == "platt" else 0,
    })
    wb.finish()

    return report


def _run_modal_job(config_path: str, gpu_type: str = "L4") -> Dict[str, Any]:
    from modal_jobs.common import VOLUME_MOUNT, get_base_image, get_secret, get_volume, require_modal

    modal = require_modal()
    cfg = load_config(config_path)
    app = modal.App("aml-v2-train-gnn")
    vol = get_volume(cfg.modal.volume_name)
    image = get_base_image().pip_install("torch>=2.2,<2.10", "torch-geometric>=2.5,<2.9", "wandb")

    @app.function(
        image=image,
        gpu=gpu_type,
        volumes={VOLUME_MOUNT: vol},
        secrets=[get_secret(cfg.modal.secret_name)],
        timeout=cfg.modal.gnn_timeout_sec,
    )
    def train_remote(cfg_path: str) -> Dict[str, Any]:
        import sys
        sys.path.insert(0, "/root")
        vol_root = Path(VOLUME_MOUNT)
        res = run_gnn_pipeline(
            config_path=f"/root/{cfg_path}",
            data_dir_override=vol_root / "processed",
            xgb_dir_override=vol_root / "artifacts" / "xgb",
            out_dir_override=vol_root / "artifacts" / "gnn",
            device_str="cuda",
        )
        vol.commit()
        return res

    with app.run():
        return train_remote.remote(config_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train Branch B Directed Multigraph GNN + Fusion.")
    parser.add_argument("--config", default="configs/smoke_test.yaml", help="YAML config path")
    parser.add_argument("--smoke-test", action="store_true", help="Run locally on CPU without Modal")
    parser.add_argument("--gpu", default="L4", help="Modal GPU type (T4, L4, A10G)")
    parser.add_argument("--data-dir", default=None, help="Optional processed data dir override")
    parser.add_argument("--xgb-dir", default=None, help="Optional XGBoost artifacts dir override")
    parser.add_argument("--out", default=None, help="Optional output dir override")
    args = parser.parse_args()

    if args.smoke_test:
        report = run_gnn_pipeline(
            config_path=args.config,
            data_dir_override=args.data_dir,
            xgb_dir_override=args.xgb_dir,
            out_dir_override=args.out,
            device_str="cpu",
        )
        print(f"[train_gnn] Smoke complete in {report['elapsed_sec']}s | device={report['device']}")
        print(f"  Graph stats: {report['graph_stats']}")
        print(f"  Calibrator winner: {report['calibration']['winner']} (policy={report['calibration']['selection_policy']})")
        print(f"  Val metrics:  {report['val_metrics']}")
        print(f"  Test metrics: {report['test_metrics']}")
        if report["fusion"]:
            print(f"  Fusion: keep={report['fusion']['keep_fusion']} | val_pr_auc={report['fusion']['val_pr_auc']}")
        if report["comparison"]:
            print("  Comparison Test PR-AUC:", {
                m: d["overall"]["pr_auc"] for m, d in report["comparison"]["models"].items()
            })
    else:
        report = _run_modal_job(args.config, gpu_type=args.gpu)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


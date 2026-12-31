"""Explain M3.5 Test alerts with the saved checkpoint on CPU, or run synthetic smoke."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import torch_geometric

from modal_jobs.train_gnn import run_gnn_pipeline
from src.config import V2Config, load_config
from src.data.ibm_aml_loader import load_ibm_aml
from src.data.patterns_parser import match_patterns_to_transactions, parse_patterns_file
from src.data.synthetic_mini import generate_synthetic_aml
from src.data.temporal_split import SPLIT_TEST, assign_temporal_split
from src.explainability.fidelity_eval import evaluate_fidelity, summarize_fidelity
from src.explainability.gnn_explainer import GNNExplainer, TransactionMetadata
from src.explainability.pattern_detector import PatternDetector, structural_agreement
from src.graph.graph_builder import build_causal_multigraph
from src.graph.temporal_sampler import CausalTemporalSampler
from src.models.gnn_aml import DirectedMultigraphGNN
from src.triage.priority_ranker import compute_priority_score

logger = logging.getLogger(__name__)


def match_labels(tx_df: pd.DataFrame, patterns_path: Path, cfg: V2Config) -> pd.DataFrame:
    blocks, _ = parse_patterns_file(patterns_path)
    _, labels, _ = match_patterns_to_transactions(
        blocks, tx_df, timestamp_format=cfg.data.timestamp_format,
        unpatterned_label=cfg.data.unpatterned_label, known_typologies=tuple(cfg.data.typologies),
    )
    return labels


def load_typologies(labels: pd.DataFrame, typologies: list[str]) -> dict[int, set[str]]:
    if labels.empty:
        return {}
    column = next((name for name in ("typologies", "pattern_type", "primary_typology") if name in labels), None)
    if column is None:
        raise ValueError("Pattern labels require a typologies, pattern_type, or primary_typology column.")
    known = set(typologies)
    per_tx: dict[int, set[str]] = defaultdict(set)
    for tx_id, value in labels[["tx_id", column]].dropna().itertuples(index=False, name=None):
        matched = {name.strip() for name in str(value).upper().split("|")} & known
        if matched:
            per_tx[int(tx_id)].update(matched)
    return dict(per_tx)


def sample_alerts(predictions: pd.DataFrame, labels: dict[int, set[str]], typologies: list[str], *,
                  top_alerts: int, per_typology: int, min_non_ach: int) -> tuple[pd.DataFrame, dict]:
    if predictions.empty or predictions["tx_id"].duplicated().any():
        raise ValueError("Expected a nonempty Test predictions file with one row per tx_id.")
    scores = predictions.get("priority_score")
    if scores is None:
        scores = compute_priority_score(predictions["p_cal"], predictions["amount_paid_usd"])
    if not np.isfinite(scores).all():
        raise ValueError("Found non-finite alert priority scores.")
    ranked = predictions.assign(priority_score=scores).sort_values(
        ["priority_score", "tx_id"], ascending=[False, True], ignore_index=True,
    )
    reasons: dict[int, list[str]] = defaultdict(list)
    for tx_id in ranked["tx_id"].head(top_alerts):
        reasons[tx_id].append("top_alerts")

    for typology in typologies:
        members = {tx_id for tx_id, types in labels.items() if typology in types}
        for tx_id in ranked.loc[ranked["tx_id"].isin(members), "tx_id"].head(per_typology):
            reasons[tx_id].append(f"typology:{typology}")

    non_ach = ranked.loc[ranked["payment_format"].str.strip().str.upper() != "ACH", "tx_id"]
    needed = max(0, min_non_ach - int(non_ach.isin(reasons).sum()))
    for tx_id in non_ach.loc[~non_ach.isin(reasons)].head(needed):
        reasons[tx_id].append("non-ACH_supplement")

    sample = ranked.loc[ranked["tx_id"].isin(reasons)].copy()
    sample["selection_reasons"] = sample["tx_id"].map(reasons)
    return sample, {
        "priority_formula": "provided priority_score" if "priority_score" in predictions else "prob_x_log1p_amount",
        "n_test_predictions": len(ranked),
        "top_alerts_requested": top_alerts,
        "per_typology_requested": per_typology,
        "min_non_ach_requested": min_non_ach,
        "n_selected_by_typology": {
            label: sum(label in labels.get(tx_id, ()) for tx_id in sample["tx_id"])
            for label in typologies
        },
    }


def load_model(path: Path) -> tuple[DirectedMultigraphGNN, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["gnn_config"]
    model = DirectedMultigraphGNN(
        edge_dim=checkpoint["edge_dim"], num_banks=checkpoint["num_banks"],
        **{key: config[key] for key in ("hidden_dim", "num_layers", "dropout", "arch",
                                       "use_bank_embedding", "bank_embedding_dim")},
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.requires_grad_(False).eval()
    return model, checkpoint


def run(args: argparse.Namespace, cfg: V2Config, data_dir: Path,
        checkpoint_path: Path, predictions_path: Path) -> None:
    started = time.perf_counter()
    tx_path = data_dir / "transactions.parquet"
    for path in (tx_path, checkpoint_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required M3 input is missing: {path}")
    label_path = data_dir / "pattern_labels_eval.parquet"
    patterns_path = Path(args.patterns or cfg.data.patterns_txt)
    logger.info("Reading M3 transactions from %s", tx_path)
    tx_df = pd.read_parquet(tx_path).sort_values(["ts_epoch", "tx_seq"], kind="mergesort", ignore_index=True)
    if label_path.is_file() and not args.patterns:
        labels = pd.read_parquet(label_path)
        label_source = str(label_path)
    elif patterns_path.is_file():
        labels = match_labels(tx_df, patterns_path, cfg)
        label_source = str(patterns_path)
    else:
        if args.patterns:
            raise FileNotFoundError(f"Pattern file is missing: {patterns_path}")
        labels, label_source = pd.DataFrame(), None
    typologies = load_typologies(labels, cfg.data.typologies)
    sample, sampling = sample_alerts(pd.read_parquet(predictions_path), typologies, cfg.data.typologies,
                                     top_alerts=args.top_alerts, per_typology=args.per_typology,
                                     min_non_ach=args.min_non_ach)

    logger.info("Building the M3 causal message-passing graph on CPU")
    graph, _, _, _ = build_causal_multigraph(tx_df, base_currency=cfg.features.base_currency)
    sampler = CausalTemporalSampler(graph)
    metadata = TransactionMetadata(sampler, tx_df)
    del tx_df
    model, checkpoint = load_model(checkpoint_path)
    if checkpoint["num_banks"] != graph.num_banks or checkpoint["edge_dim"] != graph.target_edge_attr.shape[1] + 1:
        raise ValueError("M3 checkpoint dimensions do not match the reconstructed graph.")
    fanouts = checkpoint["gnn_config"]["num_neighbors"]
    explainer = GNNExplainer(model, sampler, metadata, num_neighbors=fanouts, epochs=args.mask_epochs)
    detector = PatternDetector()
    k_list = args.k or cfg.explainer.fidelity_k_list
    top_m = cfg.explainer.top_m_edges
    target_rows = metadata.rows_for_ids(sample["tx_id"].to_numpy())
    if not (graph.target_split[target_rows] == SPLIT_TEST).all():
        raise ValueError("Alert predictions include rows outside the Test split.")
    samples = []
    logger.info("Explaining %d Test transactions", len(sample))
    for number, (row, alert) in enumerate(zip(target_rows, sample.itertuples(index=False)), start=1):
        target = metadata.transaction(int(row))
        if (alert.ts_epoch, alert.tx_seq, alert.payment_format, alert.is_laundering) != (
            target["ts_epoch"], target["tx_seq"], target["payment_format"], graph.target_y[row],
        ):
            raise ValueError(f"M3 prediction metadata mismatch for tx_id={alert.tx_id}.")
        explanation, batch = explainer.explain(int(row), top_k=max(top_m, *k_list))
        fidelity = evaluate_fidelity(model, batch, explanation, k_list,
                                     random_trials=cfg.explainer.random_seeds, seed=cfg.seed)
        ground_truth = sorted(typologies.get(alert.tx_id, ()))
        edges = explanation.top_k_edges[:top_m]
        patterns = detector.detect(edges, target)
        stored_p = getattr(alert, "p_raw", None)
        samples.append({
            "tx_id": target["orig_tx_id"], "target": target,
            "priority_score": alert.priority_score, "selection_reasons": alert.selection_reasons,
            "payment_slice": "ACH" if target["payment_format"].strip().upper() == "ACH" else "non-ACH",
            "is_laundering": bool(alert.is_laundering),
            "m3_raw_probability": stored_p,
            "explanation_status": explanation.status,
            "n_history_transactions": explanation.n_history_transactions,
            "n_history_mp_edges": batch.edge_orig_tx_id.numel(),
            "top_k_edges": edges, "detected_patterns": patterns,
            "ground_truth_typologies": ground_truth, "fidelity": fidelity,
        })
        if number % 25 == 0 or number == len(sample):
            logger.info("Explained %d/%d transactions", number, len(sample))

    top = [sample for sample in samples if "top_alerts" in sample["selection_reasons"]]
    replay = {"with_history": [], "empty_history": []}
    for item in samples:
        if item["m3_raw_probability"] is not None:
            key = "with_history" if item["n_history_transactions"] else "empty_history"
            replay[key].append(abs(item["fidelity"]["full_probability"] - item["m3_raw_probability"]))
    if max(replay["with_history"], default=0) > 1e-3:
        raise ValueError("CPU replay differs from M3 raw scores on targets with history. Check checkpoint and dataset.")

    summary = {
        "schema_version": 1, "mode": "synthetic_mini" if args.smoke_test else "m3_5_test",
        "device": "cpu", "torch_version": torch.__version__, "pyg_version": torch_geometric.__version__,
        "inputs": {"transactions": str(tx_path), "checkpoint": str(checkpoint_path),
                   "test_predictions": str(predictions_path), "ground_truth": label_source},
        "sampling": sampling,
        "settings": {"seed": cfg.seed, "fanouts": fanouts, "mask_epochs": args.mask_epochs,
                     "examples_top_k": top_m, "fidelity_k": sorted(set(k_list)),
                     "random_trials": cfg.explainer.random_seeds, "fan_threshold": detector.fan_threshold,
                     "fan_window_seconds": detector.fan_window_seconds, "branch_threshold": detector.branch_threshold},
        "metric_definitions": {
            "fidelity_plus": "raw sigmoid p(full) minus p(after deleting top k historical transactions)",
            "fidelity_minus": "raw sigmoid p(full) minus p(after retaining top k historical transactions)",
            "effective_k": "min(requested k, number of sampled historical transactions)",
            "self_loop": "self-loops with history enter the empty ablation and have no ranked interventions",
            "random_deletion_std": "mean of within-alert standard deviations over matched-k deletions",
            "confidence_interval": "95% percentile bootstrap over paired alert-level deltas (2,000 draws)",
            "empty_ablation": "remove all historical MP edges, preserving target attributes and bank IDs",
            "empty_history_replay": "M3 batched calls can apply convolution updates on isolated nodes; M4 scores each target alone",
            "structural_agreement": "any overlap on targets with a known typology, using only the ranked prefix plus target",
        },
        "m3_replay": {key: {"n": len(values), "max_abs_raw_probability_diff": max(values, default=None)}
                      for key, values in replay.items()},
        "top_alerts": {"fidelity": summarize_fidelity(top, k_list, seed=cfg.seed),
                       "structural_agreement": structural_agreement(top, cfg.data.typologies)},
        "all_sampled": {"fidelity": summarize_fidelity(samples, k_list, seed=cfg.seed),
                        "structural_agreement": structural_agreement(samples, cfg.data.typologies)},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("sample_explanations.json", samples), ("summary.json", summary)):
        (out / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    logger.info("Saved M4 results to %s in %.2fs", out, summary["elapsed_seconds"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--m3-dir", type=Path, default=Path("reports/v2/m3_gnn_real"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--patterns", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--top-alerts", type=int)
    parser.add_argument("--per-typology", type=int)
    parser.add_argument("--min-non-ach", type=int)
    parser.add_argument("--mask-epochs", type=int)
    parser.add_argument("--k", type=int, nargs="+")
    args = parser.parse_args()
    defaults = (8, 1, 3, 8) if args.smoke_test else (100, 5, 25, 40)
    for name, default in zip(("top_alerts", "per_typology", "min_non_ach", "mask_epochs"), defaults):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.top_alerts < 1 or args.mask_epochs < 1 or min(args.per_typology, args.min_non_ach) < 0 or min(args.k or [1]) < 1:
        parser.error("Alert count, mask epochs and k must be positive. Slice sizes must be nonnegative.")

    torch.set_num_threads(1)
    default_config = "configs/smoke_test.yaml" if args.smoke_test else "configs/v2_aml.yaml"
    config_path = args.config or Path(default_config)
    cfg = load_config(config_path)
    args.out = args.out or Path("data/processed/m4_explainability_smoke" if args.smoke_test else "reports/v2/m4_explainability")
    try:
        if args.smoke_test:
            with TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                trans_csv, patterns_path = generate_synthetic_aml(data_dir, n_normal=350, seed=cfg.seed)
                tx_df, _, _ = load_ibm_aml(trans_csv)
                tx_df = assign_temporal_split(tx_df, cfg.split.train_frac, cfg.split.val_frac)
                tx_df.to_parquet(data_dir / "transactions.parquet", index=False)
                match_labels(tx_df, patterns_path, cfg).to_parquet(data_dir / "pattern_labels_eval.parquet", index=False)
                m3_dir = data_dir / "gnn"
                run_gnn_pipeline(config_path, data_dir_override=data_dir, out_dir_override=m3_dir)
                run(args, cfg, data_dir, m3_dir / "gnn_model.pt", m3_dir / "gnn_preds_test.parquet")
        else:
            config_dir = Path(cfg.data.output_dir)
            local_etl = Path("data/processed/hi_small_check")
            data_dir = args.data_dir or (
                config_dir if (config_dir / "transactions.parquet").is_file() else local_etl
            )
            run(args, cfg, data_dir, args.checkpoint or args.m3_dir / "gnn_model.pt",
                args.predictions or args.m3_dir / "gnn_preds_test.parquet")
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"M4: {exc}\n")


if __name__ == "__main__":
    main()

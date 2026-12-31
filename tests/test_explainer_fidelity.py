"""M4 regressions for transaction masks, causality, perturbations, and typologies."""

import json
import math
from dataclasses import asdict

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scripts.run_m4_explain import sample_alerts
from src.explainability.fidelity_eval import evaluate_fidelity, filter_history, probability, summarize_fidelity
from src.explainability.gnn_explainer import GNNExplainer, TransactionMetadata, batch_logit
from src.explainability.pattern_detector import PatternDetector, structural_agreement
from src.graph.graph_builder import build_causal_multigraph
from src.graph.temporal_sampler import CausalTemporalSampler
from src.models.gnn_aml import DirectedMultigraphGNN


def transaction(tx_id, src, dst, ts, seq=None):
    return dict(orig_tx_id=tx_id, from_node=src, to_node=dst, ts_epoch=ts,
                tx_seq=tx_id if seq is None else seq, amount_usd=100.25 + tx_id,
                payment_format="Wire" if tx_id % 2 else "ACH")


@pytest.fixture
def graph_input():
    transfers = [
        transaction(10, "I", "A", 100, 0),
        transaction(20, "B", "I", 110, 1),
        transaction(30, "A", "X", 120, 2),  # Only its reverse is sampled with hop 2 disabled.
        transaction(31, "I", "A", 125, 3),  # Real parallel transaction.
        transaction(32, "Y", "B", 130, 80),  # Earlier time but later sequence.
        transaction(33, "B", "A", 200, 4),  # Same minute but earlier sequence.
        transaction(40, "A", "B", 200, 5),
        transaction(50, "A", "A", 210, 6),
        transaction(60, "X", "A", 220, 7),
    ]
    node_ids = {node: i for i, node in enumerate("ABIXY")}
    tx_df = pd.DataFrame([{
        **tx, "tx_id": tx["orig_tx_id"], "from_bank": "1", "to_bank": "1",
        "from_node_id": node_ids[tx["from_node"]], "to_node_id": node_ids[tx["to_node"]],
        "amount_paid": tx["amount_usd"], "amount_received": tx["amount_usd"],
        "payment_currency": "US Dollar", "receiving_currency": "US Dollar",
        "split": int(tx["orig_tx_id"] >= 40) * 2, "is_laundering": int(tx["orig_tx_id"] >= 40),
    } for tx in transfers])
    graph, _, _, _ = build_causal_multigraph(tx_df)
    sampler = CausalTemporalSampler(graph)
    metadata = TransactionMetadata(sampler, tx_df)
    return graph, sampler, metadata, tx_df


def make_explainer(graph_input, arch="gine", fanouts=(15, 10)):
    graph, sampler, metadata, _ = graph_input
    with torch.random.fork_rng():
        torch.manual_seed(1)
        model = DirectedMultigraphGNN(graph.target_edge_attr.shape[1] + 1, graph.num_banks,
                                      arch=arch, hidden_dim=8, bank_embedding_dim=2)
    return model, GNNExplainer(model, sampler, metadata, num_neighbors=fanouts, epochs=4)


def test_grouped_deletion_removes_both_directions_but_keeps_parallel_transfers(graph_input):
    _, explainer = make_explainer(graph_input)
    explanation, batch = explainer.explain(6)
    matches = batch.edge_orig_tx_id == 10
    assert batch.edge_index[:, matches].tolist() == [[2, 0], [0, 2]]
    deleted = filter_history(batch, [10])
    kept = filter_history(batch, [10], retain=True)
    assert batch.edge_index.size(1) - deleted.edge_index.size(1) == 2
    assert not (deleted.edge_orig_tx_id == 10).any()
    assert (deleted.edge_orig_tx_id == 31).sum() == 2
    assert kept.edge_orig_tx_id.tolist() == [10, 10]
    for name in ("edge_attr", "edge_ts_epoch", "edge_tx_seq"):
        assert torch.equal(getattr(kept, name), getattr(batch, name)[matches])
    assert kept.target_attr is deleted.target_attr is batch.target_attr
    ids = [edge["orig_tx_id"] for edge in explanation.top_k_edges]
    assert len(ids) == len(set(ids)) and set(ids) == {10, 20, 30, 31}


def test_explanation_strictly_causal_and_metadata_from_original_direction(graph_input):
    _, explainer = make_explainer(graph_input, fanouts=(15, 0))
    explanation, batch = explainer.explain(6)
    assert (batch.edge_orig_tx_id == 30).sum() == 1
    assert set(batch.edge_orig_tx_id.tolist()) == {10, 20, 30, 31}
    for edge in explanation.top_k_edges:
        record, = graph_input[3].loc[lambda df: df["tx_id"] == edge["orig_tx_id"]].to_dict("records")
        for field in ("from_node", "to_node", "amount_usd", "payment_format", "ts_epoch", "tx_seq"):
            assert edge[field] == record[field]
        assert edge["ts_epoch"] < explanation.target["ts_epoch"]
        assert edge["tx_seq"] < explanation.target["tx_seq"]
        assert edge["relative_time_delta"] == pytest.approx(math.log1p(200 - edge["ts_epoch"]))
        assert 0 <= edge["importance_score"] <= 1


@pytest.mark.parametrize("target_idx,status", [(0, "empty_history"), (7, "self_loop")])
def test_empty_explanations_and_structure_ablation_are_finite(graph_input, target_idx, status):
    model, explainer = make_explainer(graph_input)
    explanation, batch = explainer.explain(target_idx)
    assert explanation.status == status
    assert explanation.top_k_edges == []
    fidelity = evaluate_fidelity(model, batch, explanation, [1], random_trials=3)
    if status == "empty_history":
        assert batch.edge_index.numel() == 0
        assert fidelity["empty_delta_probability"] == fidelity["by_k"][0]["fidelity_plus"] == 0
    else:
        assert batch.edge_index.numel() > 0
        assert fidelity["by_k"] == []
    json.dumps({"explanation": asdict(explanation), "fidelity": fidelity}, allow_nan=False)


@pytest.mark.parametrize("arch", ["gine", "sage"])
def test_explainer_to_fidelity_preserves_model_and_matches_hard_interventions(graph_input, arch):
    model, explainer = make_explainer(graph_input, arch=arch)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    explanation, batch = explainer.explain(6)
    result = evaluate_fidelity(model, batch, explanation, [1, 10], random_trials=4)
    assert explanation == explainer.explain(6)[0]
    assert model.training
    assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    top_id = explanation.top_k_edges[0]["orig_tx_id"]
    model.eval()
    with torch.no_grad():
        full = probability(float(batch_logit(model, batch)))
        deleted = probability(float(batch_logit(model, filter_history(batch, [top_id]))))
        retained = probability(float(batch_logit(model, filter_history(batch, [top_id], retain=True))))
    k1, k10 = result["by_k"]
    assert k1["fidelity_plus"] == pytest.approx(full - deleted)
    assert k1["fidelity_minus"] == pytest.approx(full - retained)
    assert k1["delta_fidelity_vs_random"] == pytest.approx(k1["fidelity_plus"] - k1["random_deletion_mean"])
    assert k10["effective_k"] == 4
    assert k10["fidelity_plus"] == pytest.approx(result["empty_delta_probability"])
    assert k10["fidelity_minus"] == k10["delta_fidelity_vs_random"] == k10["random_deletion_std"] == 0
    sample = dict(payment_slice="ACH", fidelity=result, n_history_transactions=4, explanation_status="explained")
    summary = summarize_fidelity([sample, sample], [1, 10])
    assert summary["ACH"]["by_k"]["1"]["delta_fidelity_vs_random_ci95"] == [k1["delta_fidelity_vs_random"]] * 2
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("label,history,target", [
    ("CYCLE", [("A", "B", 1), ("B", "C", 2)], ("C", "A", 3)),
    ("FAN-IN", [("A", "H", 1), ("B", "H", 2)], ("C", "H", 3)),
    ("FAN-OUT", [("H", "A", 1), ("H", "B", 2)], ("H", "C", 3)),
    ("GATHER-SCATTER", [("A", "H", 1), ("B", "H", 1), ("H", "C", 2)], ("H", "D", 3)),
    ("SCATTER-GATHER", [("S", "M1", 1), ("S", "M2", 1), ("M1", "D", 2)], ("M2", "D", 3)),
    ("BIPARTITE", [("A", "C", 1), ("A", "D", 2), ("B", "C", 3)], ("B", "D", 4)),
    ("STACK", [("A", "B", 1), ("B", "C", 2)], ("C", "D", 3)),
])
def test_detect_directed_motifs(label, history, target):
    edges = [transaction(i, *edge) for i, edge in enumerate(history)]
    target_edge = transaction(10, *target)
    detector = PatternDetector()
    detected = detector.detect(edges, target_edge)
    assert set(detected) == {label}
    assert set(detected[label]) == {e["orig_tx_id"] for e in edges} | {10}
    assert detector.detect(edges[::-1], target_edge) == detected


def test_patterns_exclude_stale_fan_parallel_peers_and_noncausal_flows():
    detector = PatternDetector(fan_window_seconds=20)
    fan = [transaction(1, "A", "H", 1), transaction(2, "B", "H", 30), transaction(3, "B", "H", 31)]
    assert "FAN-IN" not in detector.detect(fan, transaction(10, "C", "H", 40))
    paths = [transaction(1, "S", "M1", 11), transaction(2, "M1", "D", 11),
             transaction(3, "S", "M2", 12)]
    assert "SCATTER-GATHER" not in detector.detect(paths, transaction(10, "M2", "D", 14))
    assert "CYCLE" not in detector.detect([transaction(1, "A", "B", 2)], transaction(2, "B", "A", 2))


def test_alert_selection_and_structural_agreement_with_multilabel():
    preds = pd.DataFrame({"tx_id": [1, 2, 3, 4], "payment_format": ["ACH", "ACH", "ACH", "Wire"],
                          "priority_score": [4.0, 3.0, 2.0, 1.0]})
    labels = {2: {"CYCLE"}, 3: {"CYCLE", "RANDOM"}}
    typologies = ["CYCLE", "RANDOM"]
    sample, report = sample_alerts(preds, labels, typologies, top_alerts=1, per_typology=1, min_non_ach=1)
    assert sample["tx_id"].tolist() == [1, 2, 3, 4]
    assert sample["selection_reasons"].tolist() == [["top_alerts"], ["typology:CYCLE"],
                                                     ["typology:RANDOM"], ["non-ACH_supplement"]]
    assert report["n_selected_by_typology"] == {"CYCLE": 2, "RANDOM": 1}
    agreement = structural_agreement([
        {"ground_truth_typologies": sorted(labels[3]), "detected_patterns": {"CYCLE": [0, 1]}},
        {"ground_truth_typologies": [], "detected_patterns": {}},
    ], typologies)
    assert agreement["overall"] == {"n": 1, "n_matched": 1, "rate": 1}
    assert agreement["by_typology"]["RANDOM"]["supported"] is False

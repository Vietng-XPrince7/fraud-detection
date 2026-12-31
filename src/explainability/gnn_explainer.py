"""Optimize a sparse GNNExplainer message mask tied by historical transaction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypedDict

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

from src.graph.temporal_sampler import CausalTemporalSampler, DisjointCausalBatch
from src.models.gnn_aml import DirectedMultigraphGNN


class Transaction(TypedDict):
    orig_tx_id: int
    from_node: str
    to_node: str
    amount_usd: float
    ts_epoch: int
    tx_seq: int
    payment_format: str


class ExplainedEdge(Transaction):
    relative_time_delta: float
    relative_time_delta_seconds: int
    importance_score: float


@dataclass
class Explanation:
    target: Transaction
    top_k_edges: list[ExplainedEdge]
    status: str
    n_history_transactions: int
    full_logit: float


def batch_logit(model: DirectedMultigraphGNN, batch: DisjointCausalBatch) -> torch.Tensor:
    return model(batch.node_bank_idx, batch.edge_index, batch.edge_attr,
                 batch.target_src, batch.target_dst, batch.target_attr).squeeze(0)


class TransactionMetadata:
    """Read original directions and unencoded values from the transaction rows."""

    def __init__(self, sampler: CausalTemporalSampler, ordered_transactions: pd.DataFrame) -> None:
        self.graph = sampler.graph
        if any(not np.array_equal(ordered_transactions[col].to_numpy(), ids) for col, ids in (
            ("tx_id", self.graph.target_tx_id), ("tx_seq", self.graph.target_tx_seq),
            ("ts_epoch", self.graph.target_ts_epoch), ("from_node_id", self.graph.target_src),
            ("to_node_id", self.graph.target_dst),
        )):
            raise ValueError("Transaction metadata must align with the causal graph by (ts_epoch, tx_seq).")
        self.columns = {name: ordered_transactions[name].array
                        for name in ("from_node", "to_node", "payment_format")}
        self.index = pd.Index(self.graph.target_tx_id)

    def rows_for_ids(self, ids: Sequence[int]) -> np.ndarray:
        rows = self.index.get_indexer(ids)
        if (rows < 0).any():
            raise ValueError("Transaction ID missing from the graph.")
        return rows

    def transaction(self, row: int) -> Transaction:
        graph = self.graph
        return {
            "orig_tx_id": int(graph.target_tx_id[row]),
            "from_node": str(self.columns["from_node"][row]),
            "to_node": str(self.columns["to_node"][row]),
            "amount_usd": float(graph.target_amount_usd[row]),
            "ts_epoch": int(graph.target_ts_epoch[row]),
            "tx_seq": int(graph.target_tx_seq[row]),
            "payment_format": str(self.columns["payment_format"][row]),
        }


class GNNExplainer:
    """Fit one soft message gate per orig_tx_id on the M3 causal input graph."""

    def __init__(self, model: DirectedMultigraphGNN, sampler: CausalTemporalSampler,
                 metadata: TransactionMetadata, num_neighbors: Sequence[int] = (15, 10),
                 epochs: int = 40) -> None:
        if len(num_neighbors) != 2 or min(num_neighbors) < 0 or epochs < 1:
            raise ValueError("Use two nonnegative fanouts and at least one mask optimization epoch.")
        self.model = model
        self.sampler = sampler
        self.metadata = metadata
        self.num_neighbors = tuple(num_neighbors)
        self.epochs = epochs

    def explain(self, target_idx: int, top_k: int = 20) -> tuple[Explanation, DisjointCausalBatch]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        batch = self.sampler.build_disjoint_batch([target_idx], self.num_neighbors,
                                                  next(self.model.parameters()).device)
        target = self.metadata.transaction(target_idx)
        if not ((batch.edge_ts_epoch < target["ts_epoch"]) & (batch.edge_tx_seq < target["tx_seq"])).all():
            raise ValueError("Sampled history violates strict temporal causality.")
        ids, inverse = torch.unique(batch.edge_orig_tx_id, sorted=True, return_inverse=True)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                full_logit = batch_logit(self.model, batch)
            status = "explained"
            if target["from_node"] == target["to_node"]:
                status = "self_loop"
            elif ids.numel() == 0:
                status = "empty_history"
            explanation = Explanation(target, [], status, ids.numel(), float(full_logit))
            if status == "explained":
                scores = self._fit_mask(batch, inverse, ids.numel(), full_logit).tolist()
                ranked = sorted(zip(ids.tolist(), scores), key=lambda pair: (-pair[1], pair[0]))[:top_k]
                rows = self.metadata.rows_for_ids([tx_id for tx_id, _ in ranked])
                for row, (_, score) in zip(rows, ranked):
                    tx = self.metadata.transaction(int(row))
                    delta = target["ts_epoch"] - tx["ts_epoch"]
                    explanation.top_k_edges.append({
                        **tx, "relative_time_delta": float(np.log1p(delta)),
                        "relative_time_delta_seconds": delta, "importance_score": score,
                    })
        finally:
            self.model.train(was_training)
        return explanation, batch

    @torch.enable_grad()
    def _fit_mask(self, batch: DisjointCausalBatch, inverse: torch.Tensor,
                  n_transactions: int, full_logit: torch.Tensor) -> torch.Tensor:
        mask = torch.nn.Parameter(batch.edge_attr.new_zeros(n_transactions))
        optimizer = torch.optim.Adam([mask], lr=0.1)
        try:
            for _ in range(self.epochs):
                scores = mask.sigmoid()
                # PyG gates the actual messages in every layer, including the node contribution.
                set_masks(self.model, scores[inverse], batch.edge_index, apply_sigmoid=False)
                entropy = F.binary_cross_entropy_with_logits(mask, scores)
                preservation = F.smooth_l1_loss(batch_logit(self.model, batch), full_logit)
                loss = preservation + 0.01 * scores.mean() + 0.001 * entropy
                mask.grad, = torch.autograd.grad(loss, mask)
                optimizer.step()
        finally:
            clear_masks(self.model)
        return mask.detach().sigmoid().cpu()

"""
Branch B — Directed Multigraph Edge-Aware GNN for AML (PyTorch Geometric).

Architecture:
- Safe future-free node initialization: constant 1.0 + optional small Bank_ID Embedding
  (bucket 0 = UNKNOWN fitted strictly on Train — NO one-hot for 30,470 banks!).
- 2-layer edge-aware GNN (`GINEConv` or edge-conditioned `GraphSAGE`) operating on
  directed + reverse edges (with `is_reverse` flag encoded inside `edge_attr`).
- LayerNorm + residual connection + Dropout between message-passing layers.
- Edge classifier MLP on `[h_u, h_v, target_edge_attr]` -> scalar logit.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, MessagePassing


class EdgeConditionedSAGEConv(MessagePassing):
    """Directional edge-conditioned GraphSAGE layer aggregating [x_j, e_ji]."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__(aggr="mean")
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_lin = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight)
        return self.update_lin(torch.cat([x, agg], dim=-1))

    def message(
        self,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        msg = self.msg_mlp(torch.cat([x_j, edge_attr], dim=-1))
        if edge_weight is not None:
            msg = msg * edge_weight.view(-1, 1)
        return msg


class DirectedMultigraphGNN(nn.Module):
    """2-layer edge-aware Directed Multigraph GNN for edge-level AML scoring."""

    def __init__(
        self,
        edge_dim: int,
        num_banks: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        arch: Literal["gine", "sage"] = "gine",
        use_bank_embedding: bool = True,
        bank_embedding_dim: int = 8,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.use_bank_embedding = use_bank_embedding
        self.dropout = dropout

        node_in_dim = 1 + (bank_embedding_dim if use_bank_embedding else 0)
        if use_bank_embedding:
            self.bank_emb = nn.Embedding(max(2, num_banks), bank_embedding_dim, padding_idx=0)
        else:
            self.bank_emb = None

        self.node_proj = nn.Linear(node_in_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if arch == "gine":
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINEConv(nn=mlp, train_eps=True))
            elif arch == "sage":
                self.convs.append(EdgeConditionedSAGEConv(hidden_dim))
            else:
                raise ValueError(f"Unsupported GNN arch: {arch!r}. Use 'gine' or 'sage'.")
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_nodes(
        self,
        node_bank_idx: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute node embeddings h from strictly-past subgraph (supports optional edge_weight mask)."""
        ones = torch.ones((node_bank_idx.size(0), 1), dtype=torch.float32, device=node_bank_idx.device)
        if self.use_bank_embedding and self.bank_emb is not None:
            b_emb = self.bank_emb(node_bank_idx)
            x0 = torch.cat([ones, b_emb], dim=-1)
        else:
            x0 = ones

        h = F.relu(self.node_proj(x0))
        if edge_index.numel() == 0:
            return h

        e_h = F.relu(self.edge_proj(edge_attr))
        if edge_weight is not None:
            e_h = e_h * edge_weight.view(-1, 1)

        for conv, norm in zip(self.convs, self.norms):
            if self.arch == "gine":
                h_new = conv(h, edge_index, e_h)
            else:
                h_new = conv(h, edge_index, e_h, edge_weight=edge_weight)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new
        return h

    def forward(
        self,
        node_bank_idx: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        target_src: torch.Tensor,
        target_dst: torch.Tensor,
        target_attr: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw laundering logits [B_targets] for target edges."""
        h = self.encode_nodes(node_bank_idx, edge_index, edge_attr, edge_weight=edge_weight)
        h_u = h[target_src]
        h_v = h[target_dst]
        pair = torch.cat([h_u, h_v, target_attr], dim=-1)
        return self.edge_head(pair).squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Optional focal loss for extreme class imbalance."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()

"""
Strictly-past causal temporal neighbor sampler with super-hub fanout cap and disjoint batching.

Guarantees:
1. Every sampled message-passing edge satisfies:
       edge.ts_epoch < target.ts_epoch AND edge.tx_seq < target.tx_seq
   (excludes 100% of same-minute and future edges).
2. NO self-loops appear in message passing (inherited from CausalMultigraph.mp_*).
3. Super-hub fanout cap: at each hop, retains at most `k` MOST RECENT causal edges
   incident to each frontier node (using O(log D) searchsorted cutoff).
4. Disjoint mini-batch packing: each target edge e* receives its own isolated local
   node ID namespace so target edges at different timestamps in the same mini-batch
   can NEVER leak future edges to one another.
5. Preserves `orig_tx_id` on every sampled edge (shared by forward + reverse edges)
   for Mốc 4 GNNExplainer & Fidelity+/Fidelity- deletion by transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.graph.graph_builder import CausalMultigraph


@dataclass
class DisjointCausalBatch:
    """Isolated disjoint mini-batch ready for DirectedMultigraphGNN."""

    node_bank_idx: torch.Tensor  # [B_nodes]
    edge_index: torch.Tensor  # [2, B_edges]
    edge_attr: torch.Tensor  # [B_edges, F]
    edge_orig_tx_id: torch.Tensor  # [B_edges]
    edge_ts_epoch: torch.Tensor  # [B_edges]
    edge_tx_seq: torch.Tensor  # [B_edges]

    target_src: torch.Tensor  # [B_targets]
    target_dst: torch.Tensor  # [B_targets]
    target_attr: torch.Tensor  # [B_targets, F]
    target_y: torch.Tensor  # [B_targets]
    target_tx_id: torch.Tensor  # [B_targets]


class CausalTemporalSampler:
    """
    Fast CSR-indexed causal temporal sampler.
    Works identically on Windows CPU (without pyg-lib) and Linux/Modal GPU.
    """

    def __init__(self, graph: CausalMultigraph) -> None:
        self.graph = graph

        # Build CSR-style incoming-edge index sorted by (dst, ts_epoch, tx_seq)
        # Note: since mp_* contains BOTH forward (u->v) and reverse (v->u) edges,
        # incoming edges to node `x` capture BOTH true inbound AND true outbound transactions!
        order = np.lexsort((graph.mp_tx_seq, graph.mp_ts_epoch, graph.mp_dst))
        self.sorted_edge_idx = order.astype(np.int64)
        sorted_dst = graph.mp_dst[order]
        self.sorted_ts = graph.mp_ts_epoch[order]
        self.sorted_seq = graph.mp_tx_seq[order]

        # Build CSR pointer array [num_nodes + 1]
        counts = np.bincount(sorted_dst, minlength=graph.num_nodes)
        self.indptr = np.zeros(graph.num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, out=self.indptr[1:])

    def _sample_node_incoming(
        self,
        node_id: int,
        target_ts: int,
        target_seq: int,
        fanout: int,
    ) -> np.ndarray:
        """Return up to `fanout` most-recent mp edge indices pointing TO node_id strictly < target."""
        lo = int(self.indptr[node_id])
        hi = int(self.indptr[node_id + 1])
        if lo >= hi:
            return np.empty(0, dtype=np.int64)

        # Find cutoff where ts < target_ts in O(log D)
        ts_slice = self.sorted_ts[lo:hi]
        cut = int(np.searchsorted(ts_slice, target_ts, side="left"))
        if cut <= 0:
            return np.empty(0, dtype=np.int64)

        end = lo + cut
        start = max(lo, end - fanout)
        cand_pos = np.arange(start, end, dtype=np.int64)

        # Extra defensive check for strict tx_seq < target_seq
        seq_ok = self.sorted_seq[cand_pos] < target_seq
        if not np.all(seq_ok):
            cand_pos = cand_pos[seq_ok]
        return self.sorted_edge_idx[cand_pos]

    def sample_subgraph_for_target(
        self,
        target_idx: int,
        num_neighbors: Sequence[int] = (15, 10),
    ) -> Tuple[np.ndarray, Dict[int, int], int, int]:
        """
        Sample a strictly-past causal k-hop subgraph centered on target edge (u*, v*).

        Returns:
            (sampled_mp_edge_indices, global_to_local_node_map, local_u_star, local_v_star)
        """
        g = self.graph
        u_star = int(g.target_src[target_idx])
        v_star = int(g.target_dst[target_idx])
        t_star = int(g.target_ts_epoch[target_idx])
        s_star = int(g.target_tx_seq[target_idx])

        local_map: Dict[int, int] = {u_star: 0}
        if v_star not in local_map:
            local_map[v_star] = 1
        frontier: List[int] = list(local_map.keys())
        visited: set[int] = set(frontier)
        sampled_edges: List[np.ndarray] = []

        for fanout in num_neighbors:
            next_frontier: List[int] = []
            for node in frontier:
                e_idxs = self._sample_node_incoming(node, t_star, s_star, int(fanout))
                if len(e_idxs) == 0:
                    continue
                sampled_edges.append(e_idxs)
                srcs = g.mp_src[e_idxs]
                for src_n in srcs.tolist():
                    if src_n not in local_map:
                        local_map[src_n] = len(local_map)
                    if src_n not in visited:
                        visited.add(src_n)
                        next_frontier.append(src_n)
            frontier = next_frontier
            if not frontier:
                break

        if sampled_edges:
            all_e = np.unique(np.concatenate(sampled_edges))
        else:
            all_e = np.empty(0, dtype=np.int64)

        return all_e, local_map, local_map[u_star], local_map[v_star]

    def build_disjoint_batch(
        self,
        target_indices: Sequence[int] | np.ndarray,
        num_neighbors: Sequence[int] = (15, 10),
        device: torch.device | str = "cpu",
    ) -> DisjointCausalBatch:
        """
        Pack multiple target subgraphs into a single disjoint, leak-free mini-batch.
        Appends `relative_time_delta = log1p(target.ts_epoch - edge.ts_epoch)` to edge_attr
        (strictly > 0 for every causal MP edge; 0.0 for the target edge itself).
        """
        g = self.graph
        node_offset = 0

        bank_parts: List[np.ndarray] = []
        src_parts: List[np.ndarray] = []
        dst_parts: List[np.ndarray] = []
        attr_parts: List[np.ndarray] = []
        orig_tx_parts: List[np.ndarray] = []
        ts_parts: List[np.ndarray] = []
        seq_parts: List[np.ndarray] = []

        t_srcs: List[int] = []
        t_dsts: List[int] = []
        t_idx_list = [int(i) for i in target_indices]

        for ti in t_idx_list:
            e_idxs, local_map, lu, lv = self.sample_subgraph_for_target(ti, num_neighbors=num_neighbors)
            n_loc = len(local_map)
            glob_nodes = np.empty(n_loc, dtype=np.int64)
            for gn, ln in local_map.items():
                glob_nodes[ln] = gn
            bank_parts.append(g.node_bank_idx[glob_nodes])

            if len(e_idxs) > 0:
                l_src = np.fromiter((local_map[int(x)] + node_offset for x in g.mp_src[e_idxs]), dtype=np.int64, count=len(e_idxs))
                l_dst = np.fromiter((local_map[int(x)] + node_offset for x in g.mp_dst[e_idxs]), dtype=np.int64, count=len(e_idxs))
                e_ts = g.mp_ts_epoch[e_idxs]
                t_star = int(g.target_ts_epoch[ti])
                # Strictly-past guarantee: t_star - e_ts > 0
                rel_dt = np.log1p(np.maximum(t_star - e_ts, 0)).astype(np.float32).reshape(-1, 1)
                e_attr = np.hstack([g.mp_edge_attr[e_idxs], rel_dt])

                src_parts.append(l_src)
                dst_parts.append(l_dst)
                attr_parts.append(e_attr)
                orig_tx_parts.append(g.mp_orig_tx_id[e_idxs])
                ts_parts.append(e_ts)
                seq_parts.append(g.mp_tx_seq[e_idxs])

            t_srcs.append(lu + node_offset)
            t_dsts.append(lv + node_offset)
            node_offset += n_loc

        t_arr = np.asarray(t_idx_list, dtype=np.int64)
        t_attr_raw = g.target_edge_attr[t_arr]
        t_attr_full = np.hstack([t_attr_raw, np.zeros((len(t_arr), 1), dtype=np.float32)])
        f_dim = t_attr_full.shape[1]

        node_bank = torch.tensor(np.concatenate(bank_parts), dtype=torch.long, device=device)
        if src_parts:
            edge_index = torch.tensor(
                np.vstack([np.concatenate(src_parts), np.concatenate(dst_parts)]),
                dtype=torch.long,
                device=device,
            )
            edge_attr = torch.tensor(np.vstack(attr_parts), dtype=torch.float32, device=device)
            edge_orig_tx_id = torch.tensor(np.concatenate(orig_tx_parts), dtype=torch.long, device=device)
            edge_ts_epoch = torch.tensor(np.concatenate(ts_parts), dtype=torch.long, device=device)
            edge_tx_seq = torch.tensor(np.concatenate(seq_parts), dtype=torch.long, device=device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.empty((0, f_dim), dtype=torch.float32, device=device)
            edge_orig_tx_id = torch.empty((0,), dtype=torch.long, device=device)
            edge_ts_epoch = torch.empty((0,), dtype=torch.long, device=device)
            edge_tx_seq = torch.empty((0,), dtype=torch.long, device=device)

        return DisjointCausalBatch(
            node_bank_idx=node_bank,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_orig_tx_id=edge_orig_tx_id,
            edge_ts_epoch=edge_ts_epoch,
            edge_tx_seq=edge_tx_seq,
            target_src=torch.tensor(t_srcs, dtype=torch.long, device=device),
            target_dst=torch.tensor(t_dsts, dtype=torch.long, device=device),
            target_attr=torch.tensor(t_attr_full, dtype=torch.float32, device=device),
            target_y=torch.tensor(g.target_y[t_arr], dtype=torch.float32, device=device),
            target_tx_id=torch.tensor(g.target_tx_id[t_arr], dtype=torch.long, device=device),
        )


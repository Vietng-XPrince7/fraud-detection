"""Deterministic directed motif detection on ranked historical transactions plus the target."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Sequence

from src.explainability.gnn_explainer import Transaction

SUPPORTED_PATTERNS = ("CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER",
                      "BIPARTITE", "STACK")


def _before(first: Transaction, second: Transaction) -> bool:
    return first["ts_epoch"] < second["ts_epoch"] and first["tx_seq"] < second["tx_seq"]


def _by_boundary(edge: Transaction, boundary: Transaction) -> bool:
    return edge["ts_epoch"] <= boundary["ts_epoch"] and edge["tx_seq"] <= boundary["tx_seq"]


def _ordered(edge: Transaction) -> tuple[int, int, int]:
    return edge["ts_epoch"], edge["tx_seq"], edge["orig_tx_id"]


def _peers(edges: Sequence[Transaction], endpoint: str, *, latest: bool = False) -> dict[str, Transaction]:
    peers: dict[str, Transaction] = {}
    for edge in reversed(edges) if latest else edges:
        peers.setdefault(edge[endpoint], edge)
    return peers


def _touches(edges: Sequence[Transaction], anchors: set[str]) -> bool:
    return any(edge["from_node"] in anchors or edge["to_node"] in anchors for edge in edges)


class PatternDetector:
    """Return the first deterministic witness for each detected typology."""

    def __init__(self, fan_threshold: int = 3, fan_window_seconds: int = 3600,
                 branch_threshold: int = 2) -> None:
        if fan_threshold < 2 or branch_threshold < 2 or fan_window_seconds < 1:
            raise ValueError("Motifs need at least two distinct peers and a positive fan window.")
        self.fan_threshold = fan_threshold
        self.fan_window_seconds = fan_window_seconds
        self.branch_threshold = branch_threshold

    def detect(self, history: Sequence[Transaction], target: Transaction) -> dict[str, list[int]]:
        edges = {edge["orig_tx_id"]: edge for edge in history if _before(edge, target)}
        edges[target["orig_tx_id"]] = target
        ordered = sorted((e for e in edges.values() if e["from_node"] != e["to_node"]), key=_ordered)
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for edge in ordered:
            incoming[edge["to_node"]].append(edge)
            outgoing[edge["from_node"]].append(edge)
        anchors = {target["from_node"], target["to_node"]}
        cutoff = target["ts_epoch"] - self.fan_window_seconds
        witnesses = {
            "CYCLE": self._cycle(outgoing, anchors),
            "FAN-IN": self._fan(incoming, anchors, "from_node", cutoff),
            "FAN-OUT": self._fan(outgoing, anchors, "to_node", cutoff),
            "GATHER-SCATTER": self._gather_scatter(incoming, outgoing, anchors),
            "SCATTER-GATHER": self._scatter_gather(incoming, outgoing, anchors),
            "BIPARTITE": self._bipartite(outgoing, anchors),
            "STACK": self._stack(ordered, outgoing, anchors),
        }
        return {name: [edge["orig_tx_id"] for edge in witness]
                for name, witness in witnesses.items() if witness}

    def _fan(self, adjacency, anchors, endpoint, cutoff):
        for hub in sorted(anchors):
            recent = [edge for edge in adjacency.get(hub, ()) if edge["ts_epoch"] >= cutoff]
            distinct = list(_peers(recent, endpoint, latest=True).values())
            if len(distinct) >= self.fan_threshold:
                return sorted(distinct[:self.fan_threshold], key=_ordered)
        return []

    @staticmethod
    def _cycle(outgoing, anchors):
        adjacency = {node: _peers(edges, "to_node") for node, edges in outgoing.items()}

        def walk(start, seen, path):
            for peer, edge in adjacency.get(seen[-1], {}).items():
                if peer == start and path:
                    return path + [edge]
                if peer not in seen and len(path) < 5:
                    witness = walk(start, (*seen, peer), path + [edge])
                    if witness:
                        return witness
            return []

        for start in sorted(anchors):
            witness = walk(start, (start,), [])
            if witness:
                return witness
        return []

    def _gather_scatter(self, incoming, outgoing, anchors):
        for hub in sorted(incoming.keys() & outgoing.keys()):
            for boundary in incoming[hub]:
                inputs = _peers([e for e in incoming[hub] if _by_boundary(e, boundary)], "from_node")
                outputs = _peers([e for e in outgoing[hub] if _before(boundary, e)], "to_node")
                if len(inputs) >= self.branch_threshold and len(outputs) >= self.branch_threshold:
                    # Prefer a peer at the target so a witness can be anchored away from the hub.
                    ins = sorted(inputs, key=lambda node: (node not in anchors, node))[:self.branch_threshold]
                    outs = sorted(outputs, key=lambda node: (node not in anchors, node))[:self.branch_threshold]
                    witness = [inputs[node] for node in ins] + [outputs[node] for node in outs]
                    if _touches(witness, anchors):
                        return sorted(witness, key=_ordered)
        return []

    def _scatter_gather(self, incoming, outgoing, anchors):
        paths = defaultdict(list)
        for mid in sorted(incoming.keys() & outgoing.keys()):
            for first in incoming[mid]:
                for second in outgoing[mid]:
                    source, sink = first["from_node"], second["to_node"]
                    if source != sink and _before(first, second):
                        paths[source, sink].append((first, second))

        for _, branches in sorted(paths.items()):
            for boundary, _ in branches:
                distinct = {}
                for first, second in branches:
                    if _by_boundary(first, boundary) and _before(boundary, second):
                        distinct.setdefault(first["to_node"], (first, second))
                if len(distinct) >= self.branch_threshold:
                    mids = sorted(distinct, key=lambda node: (node not in anchors, node))[:self.branch_threshold]
                    witness = [edge for mid in mids for edge in distinct[mid]]
                    if _touches(witness, anchors):
                        return sorted(witness, key=_ordered)
        return []

    @staticmethod
    def _bipartite(outgoing, anchors):
        adjacency = {node: _peers(edges, "to_node") for node, edges in outgoing.items()}
        for left, right in combinations(sorted(adjacency), 2):
            common = (adjacency[left].keys() & adjacency[right].keys()) - {left, right}
            if len(common) >= 2 and ({left, right} | common) & anchors:
                sinks = sorted(common, key=lambda node: (node not in anchors, node))[:2]
                return [adjacency[src][dst] for src in (left, right) for dst in sinks]
        return []

    @staticmethod
    def _stack(ordered, outgoing, anchors):
        def walk(path, seen):
            if len(path) == 3:
                return path if seen & anchors else []
            for edge in outgoing.get(path[-1]["to_node"], ()):
                peer = edge["to_node"]
                if peer not in seen and _before(path[-1], edge):
                    witness = walk(path + [edge], seen | {peer})
                    if witness:
                        return witness
            return []

        for edge in ordered:
            witness = walk([edge], {edge["from_node"], edge["to_node"]})
            if witness:
                return witness
        return []


def structural_agreement(samples: Sequence[dict], typologies: Sequence[str]) -> dict:
    """A transaction matches if any of its ground-truth typologies is detected."""
    labeled = [sample for sample in samples if sample["ground_truth_typologies"]]

    def rates(matches: Sequence[bool]) -> dict:
        return {"n": len(matches), "n_matched": sum(matches),
                "rate": sum(matches) / len(matches) if matches else None}

    supported = [sample for sample in labeled
                 if set(sample["ground_truth_typologies"]) & set(SUPPORTED_PATTERNS)]
    return {
        "overall": rates([bool(set(s["ground_truth_typologies"]) & s["detected_patterns"].keys()) for s in labeled]),
        "supported_only": rates([bool(set(s["ground_truth_typologies"]) & s["detected_patterns"].keys())
                                 for s in supported]),
        "by_typology": {
            label: {**rates([label in s["detected_patterns"] for s in labeled
                             if label in s["ground_truth_typologies"]]),
                    "supported": label in SUPPORTED_PATTERNS}
            for label in typologies
        },
    }

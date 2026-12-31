"""Normalize M4 causal explanations and M3.5 alert metadata for SAR drafting."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import IBM_AML_TYPOLOGIES
from src.triage.priority_ranker import select_daily_top_k

ACCOUNT_PATTERN = r"[A-Za-z0-9_-]+"
FORMAT_PATTERN = r"[A-Za-z0-9][A-Za-z0-9 -]*"


@dataclass(frozen=True)
class Transaction:
    tx_id: int
    from_node: str
    to_node: str
    amount_usd: float
    ts_epoch: int
    ts_utc: str
    tx_seq: int
    payment_format: str


@dataclass(frozen=True)
class EvidenceEdge(Transaction):
    importance_score: float


@dataclass(frozen=True)
class AlertMetadata:
    ts_epoch: int
    tx_seq: int
    payment_format: str
    amount_usd: float
    p_cal: float
    priority_score: float
    rank: int  # Within the full Test queue for the transaction's UTC day.


@dataclass(frozen=True)
class EvidencePack:
    target: Transaction
    p_cal: float
    priority_score: float
    rank: int
    evidence_edges: tuple[EvidenceEdge, ...]
    detected_motifs: dict[str, tuple[int, ...]]
    fidelity_plus_k20: float | None
    empty_history_drop: float
    confidence_note: str

    def to_dict(self) -> dict:
        payload = asdict(self)
        for edge in payload["evidence_edges"]:
            edge["orig_tx_id"] = edge.pop("tx_id")
        return payload


def _integer(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative integer for {field}.")
    return value


def _number(value: object, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number for {field}.")
    return float(value)


def _transaction_fields(row: dict) -> dict:
    ts_epoch = _integer(row["ts_epoch"], "ts_epoch")
    ts_utc = datetime.fromtimestamp(ts_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    amount = _number(row["amount_usd"], "amount_usd")
    if amount < 0:
        raise ValueError("Transaction amount_usd must be nonnegative.")
    for field, pattern in (("from_node", ACCOUNT_PATTERN), ("to_node", ACCOUNT_PATTERN),
                           ("payment_format", FORMAT_PATTERN)):
        if not isinstance(row[field], str) or not re.fullmatch(pattern, row[field]):
            raise ValueError(f"Invalid {field} in transaction metadata.")
    return dict(tx_id=_integer(row["orig_tx_id"], "orig_tx_id"), from_node=row["from_node"],
                to_node=row["to_node"], amount_usd=amount, ts_epoch=ts_epoch, ts_utc=ts_utc,
                tx_seq=_integer(row["tx_seq"], "tx_seq"), payment_format=row["payment_format"])


def build_evidence_pack(explanation: dict, alert: AlertMetadata, *, top_k: int = 20) -> EvidencePack:
    """Check provenance and keep at most one strictly causal edge per transaction ID."""
    if top_k < 0:
        raise ValueError("top_k must be nonnegative.")
    target = Transaction(**_transaction_fields(explanation["target"]))
    priority = _number(explanation["priority_score"], "priority_score")
    if (explanation["tx_id"] != target.tx_id or target.ts_epoch != alert.ts_epoch
            or target.tx_seq != alert.tx_seq or target.payment_format != alert.payment_format
            or not math.isclose(target.amount_usd, alert.amount_usd, abs_tol=0.01, rel_tol=0)
            or not math.isclose(priority, alert.priority_score, abs_tol=1e-10, rel_tol=0)):
        raise ValueError(f"M3.5/M4 alert metadata mismatch for tx_id={target.tx_id}.")
    if not 0 <= alert.p_cal <= 1 or priority < 0 or alert.rank < 1:
        raise ValueError(f"Invalid calibration or queue rank for tx_id={target.tx_id}.")

    history: dict[int, EvidenceEdge] = {}
    for row in explanation["top_k_edges"]:
        edge = EvidenceEdge(**_transaction_fields(row), importance_score=_number(row["importance_score"], "importance_score"))
        if not (edge.tx_id != target.tx_id and edge.ts_epoch < target.ts_epoch and edge.tx_seq < target.tx_seq):
            raise ValueError(f"Transaction {edge.tx_id} violates strict past for target {target.tx_id}.")
        if not 0 <= edge.importance_score <= 1:
            raise ValueError(f"Invalid importance score for tx_id={edge.tx_id}.")
        if edge.tx_id in history and edge != history[edge.tx_id]:
            raise ValueError(f"Conflicting evidence for tx_id={edge.tx_id}.")
        history[edge.tx_id] = edge
    edges = tuple(sorted(history.values(), key=lambda edge: (-edge.importance_score, edge.tx_id))[:top_k])
    included_ids = {target.tx_id} | {edge.tx_id for edge in edges}

    motifs = {}
    for motif, witness in sorted(explanation["detected_patterns"].items()):
        if (motif not in IBM_AML_TYPOLOGIES or motif == "RANDOM" or not witness
                or len(witness) != len(set(witness)) or not set(witness) <= (history.keys() | {target.tx_id})):
            raise ValueError(f"Invalid motif witness for tx_id={target.tx_id}.")
        if set(witness) <= included_ids:
            motifs[motif] = tuple(witness)
    if motifs:
        note = "The listed motifs are structural signals from ranked causal evidence and require investigator review."
    elif explanation["explanation_status"] == "self_loop":
        note = "The target is a self-loop. Ranked 2-hop evidence and motif confirmation are unavailable."
    else:
        note = "The available causal 2-hop evidence contains no detected motif. Investigate the alert without a typology claim."

    fidelity = explanation["fidelity"]
    f20 = next((_number(row["fidelity_plus"], "fidelity_plus_k20") for row in fidelity["by_k"] if row["k"] == 20), None)
    return EvidencePack(target, alert.p_cal, priority, alert.rank, edges, motifs, f20,
                        _number(fidelity["empty_delta_probability"], "empty_history_drop"), note)


def load_evidence_packs(explanations_path: Path, predictions_path: Path, *, top_k: int = 20) -> list[EvidencePack]:
    """Load all M4 cases. Calculate UTC-day ranks over the entire M3.5 Test file."""
    explanations = json.loads(explanations_path.read_text(encoding="utf-8"))
    ids = {row["tx_id"] for row in explanations}
    if not ids or len(ids) != len(explanations):
        raise ValueError("M4 explanations must contain unique target transactions.")
    columns = ["tx_id", "tx_seq", "ts_epoch", "payment_format", "amount_paid_usd", "p_cal"]
    predictions = pd.read_parquet(predictions_path, columns=columns).sort_values("tx_id", kind="stable")
    if predictions["tx_id"].duplicated().any():
        raise ValueError("M3.5 Test predictions must have one row per transaction ID.")
    ranked = select_daily_top_k(predictions, daily_k=100)
    relevant = ranked.loc[ranked["tx_id"].isin(ids)]
    metadata = {r.tx_id: AlertMetadata(r.ts_epoch, r.tx_seq, r.payment_format, r.amount_paid_usd, r.p_cal,
                                       r.priority_score, r.rank_in_day) for r in relevant.itertuples(index=False)}
    if ids - metadata.keys():
        raise ValueError("Some M4 targets are missing from M3.5 Test predictions.")
    return [build_evidence_pack(row, metadata[row["tx_id"]], top_k=top_k) for row in explanations]

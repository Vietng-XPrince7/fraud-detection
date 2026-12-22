"""
[EVAL ONLY] Fault-tolerant parser & FIFO/multiset matcher for HI-Small_Patterns.txt.

STRICT ISOLATION RULE:
    This module MUST NEVER be imported by feature builders, graph builders,
    model trainers, or LLM prompt generators. It is strictly reserved for
    offline evaluation (8-typology Recall, Pattern Recall@k, and Pattern Detector F1).

Key guarantees (audited in Mốc 1.5):
1. Shared normalization helpers with ibm_aml_loader.py (normalize_bank_id, normalize_account_id)
   so leading-zero bank IDs ('021174' vs '21174') always match identically.
2. Float64 / Decimal-safe amount keys (round(..., 6) from float64) so 9-12 digit amounts
   like 5738987.96 and >2-decimal Bitcoin amounts never suffer float32 rounding drift.
3. Memory-efficient two-tier candidate indexing for ~5M-row datasets:
   - Tier 1 indexes ONLY is_laundering == 1 rows (~5K rows instead of 5M!).
   - Tier 2 fallback runs ONLY for any pattern signatures left unmatched after Tier 1,
     scanning strictly rows whose ts_epoch AND from_node match those unmatched signatures.
4. FIFO / multiset consumption prevents duplicate blow-up for identical same-minute rows
   while recording multi-label memberships in bridge table (tx_id, pattern_id, typology).
5. Assigns 'UNPATTERNED' to all is_laundering == 1 rows not matched to any pattern block.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd

from src.config import IBM_AML_TYPOLOGIES, UNPATTERNED_TYPOLOGY
from src.data.ibm_aml_loader import (
    normalize_account_id,
    normalize_bank_id,
    parse_timestamp_to_epoch,
)

logger = logging.getLogger(__name__)

EVAL_ONLY = True

_BEGIN_RE = re.compile(r"^\s*BEGIN\s+LAUNDERING\s+ATTEMPT\s*-\s*(.+?)\s*$", re.IGNORECASE)
_END_RE = re.compile(r"^\s*END\s+LAUNDERING\s+ATTEMPT\b", re.IGNORECASE)

TxSignature = Tuple[int, str, str, str, str, float, str, float, str, str]


@dataclass
class PatternBlock:
    pattern_id: int
    typology: str
    raw_header: str
    lines: List[str] = field(default_factory=list)


def _norm_currency_or_fmt(val: Any) -> str:
    return str(val).strip().lower()


def _norm_amount(val: Any) -> float:
    """Round float64 amount to 6 decimals — exact for 9-12 digit fiat and crypto."""
    return round(float(val), 6)


def extract_typology_name(raw_suffix: str) -> str:
    """
    Extract canonical uppercase typology name before any ':' suffix.
    Example: 'CYCLE: Max 12 hops' -> 'CYCLE', 'scatter-gather: 4' -> 'SCATTER-GATHER'.
    """
    head = raw_suffix.split(":", 1)[0].strip().upper()
    head = re.sub(r"\s+", "-", head)
    return head


def parse_patterns_file(patterns_txt: str | Path) -> Tuple[List[PatternBlock], Dict[str, Any]]:
    """Parse HI-Small_Patterns.txt into PatternBlock objects with fault-tolerant boundaries."""
    path = Path(patterns_txt)
    if not path.exists():
        raise FileNotFoundError(f"Patterns file not found: {path}")

    blocks: List[PatternBlock] = []
    current: Optional[PatternBlock] = None
    malformed_lines = 0
    orphan_lines = 0
    next_id = 0

    def _close_current() -> None:
        nonlocal current
        if current is not None:
            if current.lines:
                blocks.append(current)
            current = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if current is not None and current.lines:
                    _close_current()
                continue

            begin_match = _BEGIN_RE.match(line)
            if begin_match:
                _close_current()
                raw_suffix = begin_match.group(1)
                typology = extract_typology_name(raw_suffix)
                current = PatternBlock(
                    pattern_id=next_id,
                    typology=typology,
                    raw_header=line,
                )
                next_id += 1
                continue

            if _END_RE.match(line):
                _close_current()
                continue

            if current is None:
                orphan_lines += 1
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                malformed_lines += 1
                continue
            current.lines.append(line)

    _close_current()

    typology_block_counts = Counter(b.typology for b in blocks)
    parse_stats = {
        "patterns_file": str(path),
        "n_blocks": len(blocks),
        "n_pattern_lines": sum(len(b.lines) for b in blocks),
        "malformed_lines": malformed_lines,
        "orphan_lines": orphan_lines,
        "block_counts_by_typology": dict(sorted(typology_block_counts.items())),
    }
    logger.info(
        "[patterns_parser] Parsed %d pattern blocks (%d tx lines, %d malformed, %d orphan)",
        parse_stats["n_blocks"],
        parse_stats["n_pattern_lines"],
        malformed_lines,
        orphan_lines,
    )
    return blocks, parse_stats


def _build_signature_lookup(cand_df: pd.DataFrame) -> Dict[TxSignature, List[int]]:
    """Build signature -> sorted tx_ids (ascending by tx_seq) ONLY over candidate rows."""
    if len(cand_df) == 0:
        return {}
    ordered = cand_df.sort_values("tx_seq", kind="mergesort")
    lookup: Dict[TxSignature, List[int]] = defaultdict(list)

    for row in ordered[
        [
            "tx_id",
            "ts_epoch",
            "from_bank",
            "from_account",
            "to_bank",
            "to_account",
            "amount_received",
            "receiving_currency",
            "amount_paid",
            "payment_currency",
            "payment_format",
        ]
    ].itertuples(index=False, name=None):
        (
            tx_id,
            ts_epoch,
            from_bank,
            from_account,
            to_bank,
            to_account,
            amount_received,
            receiving_currency,
            amount_paid,
            payment_currency,
            payment_format,
        ) = row
        sig: TxSignature = (
            int(ts_epoch),
            normalize_bank_id(from_bank),
            normalize_account_id(from_account),
            normalize_bank_id(to_bank),
            normalize_account_id(to_account),
            _norm_amount(amount_received),
            _norm_currency_or_fmt(receiving_currency),
            _norm_amount(amount_paid),
            _norm_currency_or_fmt(payment_currency),
            _norm_currency_or_fmt(payment_format),
        )
        lookup[sig].append(int(tx_id))
    return lookup


def _parse_pattern_lines_batch(
    blocks: List[PatternBlock], ts_format: str = "%Y/%m/%d %H:%M"
) -> Tuple[List[List[Optional[TxSignature]]], int]:
    """Parse all pattern lines and batch-convert timestamps for speed."""
    raw_ts_list: List[str] = []
    parsed_meta: List[Tuple[int, int, List[str]]] = []
    invalid_lines = 0

    for b_idx, block in enumerate(blocks):
        for l_idx, line in enumerate(block.lines):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                invalid_lines += 1
                continue
            raw_ts_list.append(parts[0])
            parsed_meta.append((b_idx, l_idx, parts))

    block_sigs: List[List[Optional[TxSignature]]] = [[None] * len(b.lines) for b in blocks]
    if not raw_ts_list:
        return block_sigs, invalid_lines

    unique_ts = list(dict.fromkeys(raw_ts_list))
    ts_epochs = parse_timestamp_to_epoch(pd.Series(unique_ts), ts_format=ts_format).tolist()
    ts_map = dict(zip(unique_ts, ts_epochs))

    for (b_idx, l_idx, parts) in parsed_meta:
        try:
            ts_ep = int(ts_map[parts[0]])
            sig: TxSignature = (
                ts_ep,
                normalize_bank_id(parts[1]),
                normalize_account_id(parts[2]),
                normalize_bank_id(parts[3]),
                normalize_account_id(parts[4]),
                _norm_amount(parts[5]),
                _norm_currency_or_fmt(parts[6]),
                _norm_amount(parts[7]),
                _norm_currency_or_fmt(parts[8]),
                _norm_currency_or_fmt(parts[9]),
            )
            block_sigs[b_idx][l_idx] = sig
        except (ValueError, TypeError, KeyError):
            invalid_lines += 1

    return block_sigs, invalid_lines


def match_patterns_to_transactions(
    blocks: List[PatternBlock],
    tx_df: pd.DataFrame,
    timestamp_format: str = "%Y/%m/%d %H:%M",
    unpatterned_label: str = UNPATTERNED_TYPOLOGY,
    known_typologies: Tuple[str, ...] = IBM_AML_TYPOLOGIES,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Match pattern lines to transactions using two-tier memory-safe FIFO/multiset consumption.

    Tier 1: Indexes ONLY is_laundering == 1 rows (e.g., ~5K rows out of 5M).
    Tier 2: For any signature missing from Tier 1, scans ONLY non-laundering rows matching
            both needed ts_epoch AND from_node to guarantee zero false misses.
    """
    block_sigs, invalid_lines = _parse_pattern_lines_batch(blocks, ts_format=timestamp_format)

    # Collect all distinct signatures required by Patterns.txt
    needed_sigs = {sig for sigs in block_sigs for sig in sigs if sig is not None}

    # Tier 1: Index ONLY laundering rows (~5K rows instead of 5M!)
    laund_mask = tx_df["is_laundering"] == 1
    laund_df = tx_df.loc[laund_mask]
    all_candidates = _build_signature_lookup(laund_df)

    # Tier 2 fallback: check if any pattern signature wasn't found among laundering rows
    missing_sigs = needed_sigs - set(all_candidates.keys())
    tier2_candidate_rows = 0
    if missing_sigs:
        miss_ts = {s[0] for s in missing_sigs}
        miss_from = {f"{s[1]}_{s[2]}" for s in missing_sigs}
        fallback_mask = (~laund_mask) & tx_df["ts_epoch"].isin(miss_ts) & tx_df["from_node"].isin(miss_from)
        fallback_df = tx_df.loc[fallback_mask]
        tier2_candidate_rows = int(len(fallback_df))
        if tier2_candidate_rows > 0:
            fb_lookup = _build_signature_lookup(fallback_df)
            for sig in missing_sigs:
                if sig in fb_lookup:
                    all_candidates[sig] = fb_lookup[sig]

    unclaimed_queues: Dict[TxSignature, Deque[int]] = {
        sig: deque(all_candidates[sig]) for sig in needed_sigs if sig in all_candidates
    }

    bridge_rows: List[Tuple[int, int, str]] = []
    tx_typologies: Dict[int, List[str]] = defaultdict(list)
    tx_patterns: Dict[int, List[int]] = defaultdict(list)

    matched_lines = 0
    unmatched_lines = 0
    multilabel_reuse_hits = 0

    for b_idx, block in enumerate(blocks):
        used_in_block: set[int] = set()
        for sig in block_sigs[b_idx]:
            if sig is None:
                continue

            candidates = all_candidates.get(sig)
            if not candidates:
                unmatched_lines += 1
                continue

            chosen_tx: Optional[int] = None
            q = unclaimed_queues[sig]

            # 1) Prefer consuming an unclaimed tx_id in FIFO order
            while q:
                cand = q.popleft()
                if cand not in used_in_block:
                    chosen_tx = cand
                    break

            # 2) Multi-label reuse if all rows with this signature were already claimed
            if chosen_tx is None:
                for cand in candidates:
                    if cand not in used_in_block:
                        chosen_tx = cand
                        multilabel_reuse_hits += 1
                        break

            if chosen_tx is None:
                unmatched_lines += 1
                continue

            used_in_block.add(chosen_tx)
            matched_lines += 1
            bridge_rows.append((chosen_tx, block.pattern_id, block.typology))
            tx_patterns[chosen_tx].append(block.pattern_id)
            if block.typology not in tx_typologies[chosen_tx]:
                tx_typologies[chosen_tx].append(block.typology)

    bridge_df = pd.DataFrame(bridge_rows, columns=["tx_id", "pattern_id", "typology"])
    if len(bridge_df):
        bridge_df["tx_id"] = bridge_df["tx_id"].astype("int64")
        bridge_df["pattern_id"] = bridge_df["pattern_id"].astype("int32")
        bridge_df["typology"] = bridge_df["typology"].astype("category")
    else:
        bridge_df = pd.DataFrame(
            {
                "tx_id": pd.Series(dtype="int64"),
                "pattern_id": pd.Series(dtype="int32"),
                "typology": pd.Series(dtype="category"),
            }
        )

    # Fast lookup restricted to laundering + matched tx_ids (avoid building 5M-entry dict!)
    eval_mask = laund_mask | tx_df["tx_id"].isin(list(tx_patterns.keys()))
    eval_sub = tx_df.loc[eval_mask, ["tx_id", "is_laundering"] + (["split"] if "split" in tx_df.columns else [])]
    eval_sub = eval_sub.sort_values("tx_id", kind="mergesort")

    laund_map = dict(zip(eval_sub["tx_id"].tolist(), eval_sub["is_laundering"].tolist()))
    split_map = dict(zip(eval_sub["tx_id"].tolist(), eval_sub["split"].tolist())) if "split" in eval_sub.columns else {}
    all_eval_tx_ids = eval_sub["tx_id"].tolist()

    label_rows = []
    for tx_id in all_eval_tx_ids:
        tx_id_int = int(tx_id)
        typs = sorted(tx_typologies.get(tx_id_int, []))
        pats = tx_patterns.get(tx_id_int, [])
        is_patterned = len(typs) > 0
        primary_typ = tx_typologies[tx_id_int][0] if is_patterned else unpatterned_label
        typ_joined = "|".join(typs) if is_patterned else unpatterned_label
        row = {
            "tx_id": tx_id_int,
            "is_laundering": int(laund_map.get(tx_id_int, 0)),
            "primary_typology": primary_typ,
            "typologies": typ_joined,
            "n_patterns": len(pats),
            "is_patterned": bool(is_patterned),
        }
        if split_map:
            row["split"] = int(split_map.get(tx_id_int, -1))
        label_rows.append(row)

    labels_eval_df = pd.DataFrame(label_rows)
    if len(labels_eval_df):
        labels_eval_df["tx_id"] = labels_eval_df["tx_id"].astype("int64")
        labels_eval_df["is_laundering"] = labels_eval_df["is_laundering"].astype("int8")
        labels_eval_df["n_patterns"] = labels_eval_df["n_patterns"].astype("int32")

    laund_eval = labels_eval_df.loc[labels_eval_df["is_laundering"] == 1] if len(labels_eval_df) else labels_eval_df
    primary_counts = dict(sorted(Counter(laund_eval["primary_typology"]).items())) if len(laund_eval) else {}
    total_laundering = int(laund_mask.sum())
    reconciled_total = int(sum(primary_counts.values()))
    n_multilabel = int((laund_eval["n_patterns"] > 1).sum()) if len(laund_eval) else 0
    n_unpatterned = int(primary_counts.get(unpatterned_label, 0))
    n_patterned_not_laund = int(
        ((labels_eval_df["is_laundering"] == 0) & labels_eval_df["is_patterned"]).sum()
    ) if len(labels_eval_df) else 0

    match_stats: Dict[str, Any] = {
        "total_laundering_in_window": total_laundering,
        "reconciled_primary_total": reconciled_total,
        "reconciliation_exact": (reconciled_total == total_laundering),
        "matched_pattern_lines": matched_lines,
        "unmatched_pattern_lines": unmatched_lines,
        "invalid_pattern_lines": invalid_lines,
        "multilabel_reuse_hits": multilabel_reuse_hits,
        "tier1_laundering_candidates": int(len(laund_df)),
        "tier2_fallback_candidates": tier2_candidate_rows,
        "n_bridge_rows": int(len(bridge_df)),
        "n_multilabel_laundering_txs": n_multilabel,
        "n_unpatterned_laundering_txs": n_unpatterned,
        "n_patterned_but_non_laundering_txs": n_patterned_not_laund,
        "known_typologies": list(known_typologies),
        "primary_typology_counts": primary_counts,
    }
    logger.info(
        "[patterns_parser] Matched %d lines (unmatched=%d, tier1=%d, tier2=%d, multi-label reuse=%d) | "
        "laundering=%d reconciled=%d (UNPATTERNED=%d, multi-label txs=%d)",
        matched_lines,
        unmatched_lines,
        int(len(laund_df)),
        tier2_candidate_rows,
        multilabel_reuse_hits,
        total_laundering,
        reconciled_total,
        n_unpatterned,
        n_multilabel,
    )
    return bridge_df, labels_eval_df, match_stats

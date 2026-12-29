"""
Static FX-to-USD converter fitted STRICTLY on Train (split == 0).

Handles all 15 IBM AML currencies and extreme amount ranges (1e-6 to 1.046e12)
in float64 before taking log1p(amount_usd) to prevent overflow and precision loss.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FXConverter:
    """Fits static currency -> USD exchange rates from Train cross-currency pairs."""

    def __init__(self, base_currency: str = "US Dollar") -> None:
        self.base_currency = base_currency
        self.rates_to_usd_: Dict[str, float] = {base_currency: 1.0}
        self.fallback_currencies_: List[str] = []

    def fit(self, train_df: pd.DataFrame) -> "FXConverter":
        """
        Derive currency -> USD rates using ONLY Train rows.
        1 USD = 1.0; for cross-currency pairs (C_paid != C_recv) with positive amounts,
        compute median implied ratio amount_paid / amount_recv (C_recv -> C_paid).
        Resolve all reachable currencies from base_currency via BFS.
        """
        pay_curr = train_df["payment_currency"].astype(str)
        recv_curr = train_df["receiving_currency"].astype(str)
        amt_paid = train_df["amount_paid"].to_numpy(dtype=np.float64)
        amt_recv = train_df["amount_received"].to_numpy(dtype=np.float64)

        all_currencies = sorted(set(pay_curr.unique().tolist()) | set(recv_curr.unique().tolist()))
        cross_mask = (pay_curr != recv_curr).to_numpy() & (amt_paid > 0) & (amt_recv > 0)

        # Pairwise edge ratios: edge (src -> dst) stores multiplier to convert 1 unit of src to dst
        pair_ratios: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        if cross_mask.any():
            sub_p = pay_curr.to_numpy()[cross_mask]
            sub_r = recv_curr.to_numpy()[cross_mask]
            sub_ap = amt_paid[cross_mask]
            sub_ar = amt_recv[cross_mask]
            ratios_r_to_p = sub_ap / sub_ar
            for cp, cr, ratio in zip(sub_p, sub_r, ratios_r_to_p):
                if np.isfinite(ratio) and ratio > 0:
                    pair_ratios[(cr, cp)].append(float(ratio))
                    pair_ratios[(cp, cr)].append(float(1.0 / ratio))

        # adj[known_curr] stores (other_curr, usd_multiplier) meaning:
        #   1 unit of other_curr = usd_multiplier units of known_curr
        adj: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        for (other_curr, known_curr), vals in pair_ratios.items():
            adj[known_curr].append((other_curr, float(np.median(vals))))

        # BFS from base_currency: rates[c] = USD per 1 unit of c
        rates: Dict[str, float] = {self.base_currency: 1.0}
        queue: deque[str] = deque([self.base_currency])
        while queue:
            known_curr = queue.popleft()
            known_usd = rates[known_curr]
            for other_curr, other_in_known in adj.get(known_curr, ()):
                if other_curr not in rates:
                    usd_rate = other_in_known * known_usd
                    if np.isfinite(usd_rate) and usd_rate > 0:
                        rates[other_curr] = float(usd_rate)
                        queue.append(other_curr)

        fallbacks: List[str] = []
        for c in all_currencies:
            if c not in rates:
                rates[c] = 1.0
                fallbacks.append(c)
                logger.warning(
                    "[FXConverter] Currency %r has no Train cross-rate path to %r; defaulting to 1.0",
                    c,
                    self.base_currency,
                )

        self.rates_to_usd_ = {k: float(v) for k, v in sorted(rates.items())}
        self.fallback_currencies_ = fallbacks
        return self

    def transform_amounts(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Convert amount_paid and amount_received to float64 USD and log1p."""
        pay_curr = df["payment_currency"].astype(str)
        recv_curr = df["receiving_currency"].astype(str)
        pay_rate = pay_curr.map(self.rates_to_usd_).fillna(1.0).to_numpy(dtype=np.float64)
        recv_rate = recv_curr.map(self.rates_to_usd_).fillna(1.0).to_numpy(dtype=np.float64)

        amt_paid = np.maximum(df["amount_paid"].to_numpy(dtype=np.float64), 0.0)
        amt_recv = np.maximum(df["amount_received"].to_numpy(dtype=np.float64), 0.0)

        paid_usd = amt_paid * pay_rate
        recv_usd = amt_recv * recv_rate

        # Guard against inf / NaN on extreme values
        paid_usd = np.nan_to_num(paid_usd, nan=0.0, posinf=1e15, neginf=0.0)
        recv_usd = np.nan_to_num(recv_usd, nan=0.0, posinf=1e15, neginf=0.0)

        log_paid_usd = np.log1p(paid_usd)
        log_recv_usd = np.log1p(recv_usd)

        denom = np.maximum(paid_usd, 1e-6)
        fx_spread = np.clip((paid_usd - recv_usd) / denom, -10.0, 10.0)
        is_cross = (pay_curr.to_numpy() != recv_curr.to_numpy()).astype(np.int8)

        return {
            "amount_paid_usd": paid_usd,
            "amount_received_usd": recv_usd,
            "log1p_amount_paid_usd": log_paid_usd,
            "log1p_amount_received_usd": log_recv_usd,
            "fx_spread_ratio": fx_spread,
            "is_cross_currency": is_cross,
        }

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "base_currency": self.base_currency,
            "rates_to_usd": self.rates_to_usd_,
            "fallback_currencies": self.fallback_currencies_,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "FXConverter":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        conv = cls(base_currency=payload["base_currency"])
        conv.rates_to_usd_ = {k: float(v) for k, v in payload["rates_to_usd"].items()}
        conv.fallback_currencies_ = list(payload.get("fallback_currencies", []))
        return conv


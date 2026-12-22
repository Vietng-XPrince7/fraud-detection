"""
Deterministic synthetic IBM AML HI-Small mini dataset generator for local CI & smoke tests.

Generates both HI-Small_Trans.csv and HI-Small_Patterns.txt containing:
- Realistic background normal transactions across the 10-day window (2022-09-01 .. 2022-09-10).
- Out-of-window outlier transactions BEFORE 2022-09-01 and AFTER 2022-09-10 (including laundering)
  to test window filtering and stats logging.
- ALL 8 real IBM AML typologies distributed across Train, Val, and Test periods:
  FAN-OUT, FAN-IN, CYCLE, SCATTER-GATHER, GATHER-SCATTER, BIPARTITE, STACK, RANDOM.
- UNPATTERNED laundering transactions (is_laundering == 1, NOT in Patterns.txt).
- Identical duplicate transactions in the same minute (both inside a pattern and overlapping
  across two pattern blocks) to test FIFO/multiset matching and multi-label bridge table.
- Fault-tolerant Patterns.txt edge cases: ': description' suffix on header, blank-line close,
  and missing END line before next BEGIN.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import IBM_AML_TYPOLOGIES

BASE_DT = datetime(2022, 9, 1, 0, 0, tzinfo=timezone.utc)
CURRENCIES = ["US Dollar", "Euro", "UK Pound", "Yen", "Bitcoin"]
FORMATS = ["Wire", "ACH", "Cheque", "Cash", "Credit Card", "Reinvestment", "Bitcoin"]
BANKS = ["001", "002", "010", "011", "020", "025", "100", "200"]

RAW_HEADER = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]


def _fmt_ts(dt: datetime) -> str:
    return dt.strftime("%Y/%m/%d %H:%M")


def _pattern_line(row: Tuple) -> str:
    ts, fb, fa, tb, ta, ar, rc, ap, pc, pf, _ = row
    return f"{ts},{fb},{fa},{tb},{ta},{ar:.2f},{rc},{ap:.2f},{pc},{pf},1"


def generate_synthetic_aml(
    out_dir: str | Path,
    n_normal: int = 3000,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Generate synthetic HI-Small_Trans.csv and HI-Small_Patterns.txt in out_dir."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Create pool of synthetic accounts
    accounts = [
        (str(rng.choice(BANKS)), f"{i:06X}")
        for i in range(1, 220)
    ]

    rows: List[Tuple] = []
    pattern_blocks: List[Tuple[str, List[Tuple], str]] = []  # (header_suffix, tx_rows, close_style)

    total_minutes = 10 * 24 * 60 - 1  # 2022-09-01 00:00 .. 2022-09-10 23:59

    # 1) Normal background transactions
    for _ in range(n_normal):
        minute = int(rng.integers(0, total_minutes))
        dt = BASE_DT + timedelta(minutes=minute)
        fb, fa = accounts[int(rng.integers(0, len(accounts)))]
        tb, ta = accounts[int(rng.integers(0, len(accounts)))]
        if (fb, fa) == (tb, ta):
            tb, ta = accounts[(int(rng.integers(1, len(accounts))))]
        cur_p = str(rng.choice(CURRENCIES, p=[0.50, 0.20, 0.12, 0.10, 0.08]))
        cur_r = cur_p if rng.random() < 0.85 else str(rng.choice(CURRENCIES))
        amt_paid = round(float(rng.lognormal(mean=6.0, sigma=1.4)), 2)
        amt_recv = amt_paid if cur_r == cur_p else round(amt_paid * float(rng.uniform(0.85, 1.15)), 2)
        fmt = str(rng.choice(FORMATS, p=[0.28, 0.24, 0.14, 0.10, 0.12, 0.07, 0.05]))
        rows.append((_fmt_ts(dt), fb, fa, tb, ta, amt_recv, cur_r, amt_paid, cur_p, fmt, 0))

    # 2) Out-of-window outliers BEFORE 2022-09-01 and AFTER 2022-09-10
    before_dts = [
        datetime(2022, 8, 30, 14, 20, tzinfo=timezone.utc),
        datetime(2022, 8, 31, 8, 15, tzinfo=timezone.utc),
        datetime(2022, 8, 31, 23, 58, tzinfo=timezone.utc),
        datetime(2022, 8, 31, 23, 59, tzinfo=timezone.utc),
    ]
    for i, dt in enumerate(before_dts):
        is_l = 1 if i < 2 else 0
        rows.append((_fmt_ts(dt), "001", f"PRE{i:03X}", "002", f"PRT{i:03X}", 5000.0 + i * 100, "US Dollar", 5000.0 + i * 100, "US Dollar", "Wire", is_l))

    after_dts = [
        datetime(2022, 9, 11, 0, 5, tzinfo=timezone.utc),
        datetime(2022, 9, 11, 12, 30, tzinfo=timezone.utc),
        datetime(2022, 9, 12, 3, 45, tzinfo=timezone.utc),
        datetime(2022, 9, 12, 19, 10, tzinfo=timezone.utc),
        datetime(2022, 9, 13, 6, 0, tzinfo=timezone.utc),
    ]
    for i, dt in enumerate(after_dts):
        is_l = 1 if i < 3 else 0
        rows.append((_fmt_ts(dt), "010", f"PST{i:03X}", "011", f"PSD{i:03X}", 9500.0 + i * 50, "US Dollar", 9500.0 + i * 50, "US Dollar", "ACH", is_l))

    # Helper to plant all 8 typologies inside a given day offset (Train, Val, Test)
    def _plant_all_8_typologies(phase_tag: str, day_offset_hours: int) -> None:
        base_t = BASE_DT + timedelta(hours=day_offset_hours)
        p = phase_tag

        # 1. FAN-OUT (1 -> 4)
        fanout_txs = []
        for k in range(4):
            dt = base_t + timedelta(minutes=10 + k * 5)
            fanout_txs.append((_fmt_ts(dt), "001", f"{p}FO0", "002", f"{p}FO{k+1}", 2500.0 + k * 10, "US Dollar", 2500.0 + k * 10, "US Dollar", "ACH", 1))
        rows.extend(fanout_txs)
        pattern_blocks.append(("FAN-OUT: Max 4-degree", fanout_txs, "end"))

        # 2. FAN-IN (4 -> 1)
        fanin_txs = []
        for k in range(4):
            dt = base_t + timedelta(minutes=60 + k * 5)
            fanin_txs.append((_fmt_ts(dt), "010", f"{p}FI{k+1}", "011", f"{p}FI0", 3100.0 + k * 15, "US Dollar", 3100.0 + k * 15, "US Dollar", "Wire", 1))
        rows.extend(fanin_txs)
        pattern_blocks.append(("FAN-IN", fanin_txs, "end"))

        # 3. CYCLE (A -> B -> C -> A)
        cycle_nodes = [("001", f"{p}CYA"), ("002", f"{p}CYB"), ("010", f"{p}CYC")]
        cycle_txs = []
        for k in range(3):
            u = cycle_nodes[k]
            v = cycle_nodes[(k + 1) % 3]
            dt = base_t + timedelta(minutes=120 + k * 15)
            amt = round(10000.0 * (0.97 ** k), 2)
            cycle_txs.append((_fmt_ts(dt), u[0], u[1], v[0], v[1], amt, "US Dollar", amt, "US Dollar", "Wire", 1))
        rows.extend(cycle_txs)
        # Fault-tolerant test: header suffix with ':', close with blank line
        pattern_blocks.append(("CYCLE: Max 3 hops", cycle_txs, "blank"))

        # 4. SCATTER-GATHER (S -> M1, M2, M3 -> D)
        sg_txs = []
        for k in range(3):
            dt1 = base_t + timedelta(minutes=200 + k * 5)
            dt2 = base_t + timedelta(minutes=230 + k * 5)
            sg_txs.append((_fmt_ts(dt1), "020", f"{p}SGS", "025", f"{p}SGM{k}", 4000.0, "US Dollar", 4000.0, "US Dollar", "ACH", 1))
            sg_txs.append((_fmt_ts(dt2), "025", f"{p}SGM{k}", "100", f"{p}SGD", 3880.0, "US Dollar", 3880.0, "US Dollar", "Wire", 1))
        rows.extend(sg_txs)
        pattern_blocks.append(("SCATTER-GATHER", sg_txs, "end"))

        # 5. GATHER-SCATTER (I1, I2, I3 -> Hub -> O1, O2)
        gs_txs = []
        for k in range(3):
            dt1 = base_t + timedelta(minutes=280 + k * 4)
            gs_txs.append((_fmt_ts(dt1), "001", f"{p}GSI{k}", "200", f"{p}GSH", 2200.0, "US Dollar", 2200.0, "US Dollar", "Cash", 1))
        for k in range(2):
            dt2 = base_t + timedelta(minutes=310 + k * 8)
            gs_txs.append((_fmt_ts(dt2), "200", f"{p}GSH", "010", f"{p}GSO{k}", 3150.0, "US Dollar", 3150.0, "US Dollar", "Wire", 1))
        rows.extend(gs_txs)
        pattern_blocks.append(("GATHER-SCATTER", gs_txs, "end"))

        # 6. BIPARTITE (2 inputs -> 2 outputs)
        bp_txs = [
            (_fmt_ts(base_t + timedelta(minutes=350)), "001", f"{p}BP1", "011", f"{p}BPO1", 4500.0, "US Dollar", 4500.0, "US Dollar", "Wire", 1),
            (_fmt_ts(base_t + timedelta(minutes=355)), "001", f"{p}BP1", "020", f"{p}BPO2", 4600.0, "US Dollar", 4600.0, "US Dollar", "Wire", 1),
            (_fmt_ts(base_t + timedelta(minutes=360)), "002", f"{p}BP2", "011", f"{p}BPO1", 4550.0, "US Dollar", 4550.0, "US Dollar", "ACH", 1),
            (_fmt_ts(base_t + timedelta(minutes=365)), "002", f"{p}BP2", "020", f"{p}BPO2", 4650.0, "US Dollar", 4650.0, "US Dollar", "ACH", 1),
        ]
        rows.extend(bp_txs)
        # Fault-tolerant test: missing END line before next BEGIN
        pattern_blocks.append(("BIPARTITE: 2x2", bp_txs, "none"))

        # 7. STACK (bipartite layers stacked)
        st_txs = [
            (_fmt_ts(base_t + timedelta(minutes=400)), "010", f"{p}ST1", "020", f"{p}ST2", 6100.0, "US Dollar", 6100.0, "US Dollar", "Wire", 1),
            (_fmt_ts(base_t + timedelta(minutes=410)), "020", f"{p}ST2", "025", f"{p}ST3", 5950.0, "US Dollar", 5950.0, "US Dollar", "Cheque", 1),
            (_fmt_ts(base_t + timedelta(minutes=420)), "025", f"{p}ST3", "100", f"{p}ST4", 5800.0, "US Dollar", 5800.0, "US Dollar", "ACH", 1),
        ]
        rows.extend(st_txs)
        pattern_blocks.append(("STACK", st_txs, "end"))

        # 8. RANDOM (random walk chain)
        rn_txs = [
            (_fmt_ts(base_t + timedelta(minutes=460)), "100", f"{p}RN1", "200", f"{p}RN2", 7700.0, "Euro", 7700.0, "Euro", "Wire", 1),
            (_fmt_ts(base_t + timedelta(minutes=475)), "200", f"{p}RN2", "001", f"{p}RN3", 7500.0, "Euro", 7500.0, "Euro", "Wire", 1),
            (_fmt_ts(base_t + timedelta(minutes=490)), "001", f"{p}RN3", "010", f"{p}RN4", 7300.0, "Euro", 7300.0, "Euro", "ACH", 1),
        ]
        rows.extend(rn_txs)
        pattern_blocks.append(("RANDOM", rn_txs, "end"))

        # UNPATTERNED laundering transactions (deliberately NOT added to pattern_blocks)
        rows.append((_fmt_ts(base_t + timedelta(minutes=520)), "020", f"{p}UP1", "025", f"{p}UP2", 12345.0, "US Dollar", 12345.0, "US Dollar", "Wire", 1))
        rows.append((_fmt_ts(base_t + timedelta(minutes=540)), "011", f"{p}UP3", "200", f"{p}UP4", 8888.0, "UK Pound", 8888.0, "UK Pound", "Cash", 1))

    # Plant across Train (days 1, 3, 5), Val (day 7), Test (day 9)
    _plant_all_8_typologies("TR1", 12)
    _plant_all_8_typologies("TR2", 60)
    _plant_all_8_typologies("TR3", 108)
    _plant_all_8_typologies("VA1", 160)
    _plant_all_8_typologies("TE1", 210)

    # 3) Identical same-minute duplicate transactions to test FIFO/multiset matching
    dup_ts = _fmt_ts(BASE_DT + timedelta(hours=30))
    dup_tx = (dup_ts, "001", "DUPA01", "002", "DUPB01", 1500.0, "US Dollar", 1500.0, "US Dollar", "Wire", 1)
    dup_tx_extra = (_fmt_ts(BASE_DT + timedelta(hours=30, minutes=10)), "002", "DUPB01", "010", "DUPC01", 1450.0, "US Dollar", 1450.0, "US Dollar", "Wire", 1)
    # Insert EXACTLY two identical copies of dup_tx in the same minute + 1 follow-up
    rows.extend([dup_tx, dup_tx, dup_tx_extra])
    # Pattern A claims both identical dup_tx rows (must map to 2 DISTINCT tx_ids via FIFO)
    pattern_blocks.append(("FAN-OUT: Duplicate same-minute test", [dup_tx, dup_tx], "end"))
    # Pattern B overlaps on dup_tx + dup_tx_extra (tests multi-label bridge table!)
    pattern_blocks.append(("CYCLE: Overlap multi-label test", [dup_tx, dup_tx_extra], "end"))

    # Shuffle rows mildly so loader's deterministic sort is exercised
    perm = rng.permutation(len(rows))
    shuffled_rows = [rows[i] for i in perm]

    trans_csv = out / "HI-Small_Trans.csv"
    df_out = pd.DataFrame(shuffled_rows, columns=RAW_HEADER)
    df_out.to_csv(trans_csv, index=False)

    # Write Patterns.txt
    patterns_txt = out / "HI-Small_Patterns.txt"
    with patterns_txt.open("w", encoding="utf-8") as f:
        for idx, (suffix, tx_list, close_style) in enumerate(pattern_blocks):
            f.write(f"BEGIN LAUNDERING ATTEMPT - {suffix}\n")
            for tx in tx_list:
                f.write(_pattern_line(tx) + "\n")
            if close_style == "end":
                f.write("END LAUNDERING ATTEMPT\n\n")
            elif close_style == "blank":
                f.write("\n")
            elif close_style == "none":
                # Deliberately omit END and blank line before next BEGIN
                pass
            if idx == len(pattern_blocks) - 1 and close_style == "none":
                f.write("\n")

    # Sanity assert all 8 typologies are present
    present = {suffix.split(":", 1)[0].strip().upper() for suffix, _, _ in pattern_blocks}
    assert set(IBM_AML_TYPOLOGIES).issubset(present), f"Missing typologies: {set(IBM_AML_TYPOLOGIES) - present}"
    return trans_csv, patterns_txt


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic IBM AML HI-Small mini dataset.")
    parser.add_argument("--out", default="data/processed/smoke", help="Output directory")
    parser.add_argument("--n-normal", type=int, default=3000, help="Number of normal background transactions")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    trans_csv, patterns_txt = generate_synthetic_aml(args.out, n_normal=args.n_normal, seed=args.seed)
    print(f"[synthetic_mini] Generated:\n  {trans_csv}\n  {patterns_txt}")


if __name__ == "__main__":
    main()


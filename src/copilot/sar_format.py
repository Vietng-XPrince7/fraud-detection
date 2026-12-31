"""Controlled Markdown format shared by the SAR renderer and verifier."""

from __future__ import annotations

from src.copilot.evidence_builder import EvidencePack, Transaction

HEADINGS = ("Who", "What", "When", "Where", "Why Suspicious", "Evidence Table",
            "Recommended Investigator Actions")
DISCLAIMER = "Investigator review draft based on the IBM AML HI-Small simulation."
TABLE_HEADER = (
    "| Transaction | From account | To account | Amount (USD) | Timestamp (UTC) | Payment format |",
    "| --- | --- | --- | ---: | --- | --- |",
)
NO_HISTORY = "Ranked historical evidence is unavailable for this case."
NO_MOTIFS = "Observed motifs: none in the supplied evidence."
MOTIF_PREFIX = "- Observed motif "
ACTIONS = {
    "records": "Verify the cited transfers against the transaction ledger and confirm account ownership.",
    "purpose": "Review the stated business purpose and supporting records for the target transfer.",
    "sequence": "Trace the cited motif transfers in chronological order and review connected accounts.",
    "context": "Review earlier account activity and document whether the alert has a supported explanation.",
    "disposition": "Document the investigator's disposition and route the case through internal review if warranted.",
}


def citation(tx_id: int) -> str:
    return f"[tx:{tx_id}]"


def usd(amount: float) -> str:
    return f"${amount:,.2f}"


def target_identity(target: Transaction) -> str:
    return f"Originating account `{target.from_node}` and receiving account `{target.to_node}` {citation(target.tx_id)}."


def target_flow(target: Transaction) -> str:
    return f"Directed transfer `{target.from_node}` -> `{target.to_node}` {citation(target.tx_id)}."


def target_time(target: Transaction) -> str:
    return f"Target timestamp `{target.ts_utc}` {citation(target.tx_id)}."


def score_line(pack: EvidencePack) -> str:
    fidelity = ("unavailable" if pack.fidelity_plus_k20 is None
                else f"{100 * pack.fidelity_plus_k20:+.4f} pp")
    return (f"Calibrated GNN score **{pack.p_cal:.4%}**, priority **{pack.priority_score:.6f}**, "
            f"UTC-day rank **{pack.rank}** {citation(pack.target.tx_id)}. Raw score drops: "
            f"Fidelity+ at k=20 **{fidelity}**, removing all history **{100 * pack.empty_history_drop:+.4f} pp**.")


def allowed_actions(pack: EvidencePack) -> dict[str, str]:
    excluded = "context" if pack.detected_motifs else "sequence"
    return {key: text for key, text in ACTIONS.items() if key != excluded}

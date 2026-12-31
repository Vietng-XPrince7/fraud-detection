"""Fail-closed verification of all claims in the controlled SAR Markdown format."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from src.copilot.evidence_builder import ACCOUNT_PATTERN, FORMAT_PATTERN, EvidencePack, Transaction
from src.copilot.sar_format import (
    DISCLAIMER, HEADINGS, MOTIF_PREFIX, NO_HISTORY, NO_MOTIFS, TABLE_HEADER, allowed_actions,
    citation, score_line, target_flow, target_identity, target_time,
)

_ID = r"[0-9]{1,19}"
_USD = r"\$(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2}"
_CITE = re.compile(rf"\[tx:({_ID})\]")
_PAYMENT = re.compile(rf"Payment of \*\*({_USD})\*\* via \*\*({FORMAT_PATTERN})\*\* \[tx:({_ID})\]\.?")
_EDGE = re.compile(
    rf"\| \[tx:({_ID})\] \| `({ACCOUNT_PATTERN})` \| `({ACCOUNT_PATTERN})` \| ({_USD}) \| "
    rf"`(\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}:\d{{2}}:\d{{2}}Z)` \| ({FORMAT_PATTERN}) \|"
)
_MOTIF = re.compile(rf"{re.escape(MOTIF_PREFIX)}`([A-Z-]+)` ((?:\[tx:{_ID}\])(?:, \[tx:{_ID}\])*)\.")
_SECTION = re.compile(r"^## ([^\n]+)\n", flags=re.MULTILINE)
MAX_DRAFT_CHARS = 32_768


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    grounding_rate: float
    violations: list[dict]


@dataclass
class _Checks:
    total: int = 0
    violations: list[dict] = field(default_factory=list)

    def require(self, condition: bool, code: str, location: str, tx_id: int | None = None) -> bool:
        self.total += 1
        if not condition:
            violation = {"code": code, "location": location}
            if tx_id is not None:
                violation["tx_id"] = tx_id
            self.violations.append(violation)
        return condition

    def result(self) -> VerificationResult:
        return VerificationResult(not self.violations, 1 - len(self.violations) / self.total, self.violations)


class HallucinationGuard:
    """Verify complete cited tuples. Sections outside the report grammar fail validation."""

    def __init__(self, amount_tolerance: Decimal | str = "0.01") -> None:
        self.amount_tolerance = Decimal(amount_tolerance)
        if not self.amount_tolerance.is_finite() or not 0 <= self.amount_tolerance <= Decimal("0.01"):
            raise ValueError("Amount tolerance must be between USD 0.00 and USD 0.01.")

    def verify(self, draft: str, pack: EvidencePack) -> VerificationResult:
        checks = _Checks()
        if not checks.require(isinstance(draft, str) and 0 < len(draft) <= MAX_DRAFT_CHARS,
                              "invalid_draft", "document"):
            return checks.result()
        parts = _SECTION.split(draft.strip().replace("\r\n", "\n"))
        if not checks.require(tuple(parts[1::2]) == HEADINGS, "invalid_sections", "document"):
            return checks.result()
        who, what, when, where, why, evidence, actions = (part.strip() for part in parts[2::2])
        target = pack.target
        history = {edge.tx_id: edge for edge in pack.evidence_edges}
        allowed_ids = history.keys() | {target.tx_id}
        for raw_id in _CITE.findall(draft):
            tx_id = int(raw_id)
            checks.require(raw_id == str(tx_id) and tx_id in allowed_ids, "unknown_tx_id", "citation", tx_id)

        checks.require(parts[0].strip() == f"# SAR draft {citation(target.tx_id)}\n\n{DISCLAIMER}",
                       "invalid_title", "document", target.tx_id)
        checks.require(who == target_identity(target), "target_identity_mismatch", "Who", target.tx_id)
        checks.require(where == target_flow(target), "direction_mismatch", "Where", target.tx_id)
        checks.require(when == target_time(target), "timestamp_mismatch", "When", target.tx_id)
        payment = _PAYMENT.fullmatch(what)
        if checks.require(payment is not None, "invalid_payment", "What", target.tx_id):
            amount, payment_format, raw_id = payment.groups()
            checks.require(raw_id == str(target.tx_id), "target_citation_mismatch", "What", target.tx_id)
            checks.require(payment_format == target.payment_format, "payment_format_mismatch", "What", target.tx_id)
            self._amount(checks, amount, target, "What")
        self._verify_why(checks, why, pack)
        self._verify_evidence(checks, evidence, history, target)

        permitted = {f"- {text}" for text in allowed_actions(pack).values()}
        lines = actions.splitlines()
        checks.require(bool(lines) and len(lines) == len(set(lines)), "invalid_actions", "Actions")
        for line in lines:
            checks.require(line in permitted, "unsupported_action", "Actions")
        return checks.result()

    def _amount(self, checks: _Checks, printed: str, tx: Transaction, location: str) -> None:
        amount = Decimal(printed[1:].replace(",", ""))
        checks.require(abs(amount - Decimal(str(tx.amount_usd))) <= self.amount_tolerance,
                       "amount_mismatch", location, tx.tx_id)

    @staticmethod
    def _verify_why(checks: _Checks, why: str, pack: EvidencePack) -> None:
        lines = why.splitlines()
        checks.require(lines[:1] == [score_line(pack)], "score_mismatch", "Why Suspicious")
        checks.require(lines[-1:] == [pack.confidence_note], "confidence_note_mismatch", "Why Suspicious")
        motifs = [line for line in lines[1:-1] if line]
        if not pack.detected_motifs and motifs == [NO_MOTIFS]:
            checks.require(True, "unsupported_motif", "Why Suspicious")
            return
        seen = set()
        for line in motifs:
            match = _MOTIF.fullmatch(line)
            if not checks.require(match is not None, "invalid_motif_claim", "Why Suspicious"):
                continue
            motif, refs = match.groups()
            witnesses = tuple(int(value) for value in _CITE.findall(refs))
            if checks.require(motif in pack.detected_motifs, "unsupported_motif", "Why Suspicious"):
                expected = pack.detected_motifs[motif]
                checks.require(len(witnesses) == len(expected) and set(witnesses) == set(expected),
                               "motif_witness_mismatch", "Why Suspicious")
            checks.require(motif not in seen, "duplicate_motif", "Why Suspicious")
            seen.add(motif)
        checks.require(seen == pack.detected_motifs.keys() and (bool(seen) or motifs == [NO_MOTIFS]),
                       "motif_coverage_mismatch", "Why Suspicious")

    def _verify_evidence(self, checks: _Checks, evidence: str, history: dict[int, Transaction],
                         target: Transaction) -> None:
        if not history:
            checks.require(evidence == NO_HISTORY, "unexpected_evidence", "Evidence Table")
            return
        lines = evidence.splitlines()
        checks.require(tuple(lines[:2]) == TABLE_HEADER, "invalid_evidence_header", "Evidence Table")
        seen = set()
        for line in lines[2:]:
            match = _EDGE.fullmatch(line)
            if not checks.require(match is not None, "invalid_evidence_row", "Evidence Table"):
                continue
            raw_id, src, dst, amount, ts, payment_format = match.groups()
            tx_id = int(raw_id)
            if not checks.require(raw_id == str(tx_id) and tx_id in history,
                                  "unknown_evidence_tx_id", "Evidence Table", tx_id):
                continue
            tx = history[tx_id]
            checks.require(tx_id not in seen, "duplicate_evidence", "Evidence Table", tx_id)
            seen.add(tx_id)
            checks.require(tx.ts_epoch < target.ts_epoch and tx.tx_seq < target.tx_seq,
                           "noncausal_evidence", "Evidence Table", tx_id)
            checks.require((src, dst) == (tx.from_node, tx.to_node), "direction_mismatch", "Evidence Table", tx_id)
            checks.require(ts == tx.ts_utc, "timestamp_mismatch", "Evidence Table", tx_id)
            checks.require(payment_format == tx.payment_format, "payment_format_mismatch", "Evidence Table", tx_id)
            self._amount(checks, amount, tx, "Evidence Table")
        checks.require(seen == history.keys(), "evidence_coverage_mismatch", "Evidence Table")

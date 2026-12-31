"""Benchmark grounded SAR drafting on M4 explanations and stress-test the guard."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

from src.config import IBM_AML_TYPOLOGIES
from src.copilot.evidence_builder import EvidencePack, load_evidence_packs
from src.copilot.hallucination_guard import HallucinationGuard
from src.copilot.sar_format import MOTIF_PREFIX, NO_MOTIFS, citation, usd
from src.copilot.sar_generator import Jinja2TemplateSARGenerator, LLMSARGenerator, generate_verified

EXAMPLE_IDS = (4745570, 4984057, 4671161)


def _payment_slice(pack: EvidencePack) -> str:
    return "ACH" if pack.target.payment_format.upper() == "ACH" else "non-ACH"


def _fabricated_motif(pack: EvidencePack) -> str:
    return next(label for label in ("CYCLE", *IBM_AML_TYPOLOGIES) if label not in pack.detected_motifs)


def sample_cases(packs: list[EvidencePack], per_slice: int) -> list[EvidencePack]:
    """Include three review cases, filling each slice quota by Test priority score."""
    by_id = {pack.target.tx_id: pack for pack in packs}
    missing = set(EXAMPLE_IDS) - by_id.keys()
    if missing:
        raise ValueError(f"Required M4 example transactions are missing: {sorted(missing)}")
    ranked = sorted(packs, key=lambda pack: (-pack.priority_score, pack.target.tx_id))
    selected = set(EXAMPLE_IDS)
    for group in ("ACH", "non-ACH"):
        slice_packs = [pack for pack in ranked if _payment_slice(pack) == group]
        if len(slice_packs) < per_slice:
            raise ValueError(f"Expected at least {per_slice} M4 cases in {group}.")
        needed = per_slice - sum(pack.target.tx_id in selected for pack in slice_packs)
        selected.update([pack.target.tx_id for pack in slice_packs if pack.target.tx_id not in selected][:needed])
    return [pack for pack in ranked if pack.target.tx_id in selected]


def adversarial_drafts(pack: EvidencePack, trusted: str) -> dict[str, tuple[str, str]]:
    """Inject four well-formed claim mutations independently into a trusted draft."""
    edge = next(edge for edge in pack.evidence_edges if edge.from_node != edge.to_node)
    first_fields = f"| {citation(edge.tx_id)} | `{edge.from_node}` | `{edge.to_node}` | {usd(edge.amount_usd)} |"
    fake_id = 1 + max(pack.target.tx_id, *(e.tx_id for e in pack.evidence_edges))
    false_motif = _fabricated_motif(pack)
    motif_claim = f"{MOTIF_PREFIX}`{false_motif}` {citation(edge.tx_id)}, {citation(pack.target.tx_id)}."
    if pack.detected_motifs:
        motif_draft = trusted.replace(f"\n\n{pack.confidence_note}", f"\n{motif_claim}\n\n{pack.confidence_note}", 1)
    else:
        motif_draft = trusted.replace(NO_MOTIFS, motif_claim, 1)
    return {
        "fabricated_tx_id": (trusted.replace(first_fields, first_fields.replace(citation(edge.tx_id), citation(fake_id)), 1),
                             "unknown_evidence_tx_id"),
        "reversed_flow": (trusted.replace(first_fields, f"| {citation(edge.tx_id)} | `{edge.to_node}` | "
                                          f"`{edge.from_node}` | {usd(edge.amount_usd)} |", 1), "direction_mismatch"),
        "inflated_amount": (trusted.replace(first_fields, first_fields.replace(usd(edge.amount_usd), usd(edge.amount_usd * 10 + 1000)), 1),
                            "amount_mismatch"),
        "fabricated_motif": (motif_draft, "unsupported_motif"),
    }


def _rates(results: list) -> dict:
    count = len(results)
    passed = sum(result.initial_verification.passed for result in results)
    return {"n": count, "initial_passed": passed, "initial_pass_rate": passed / count,
            "mean_initial_grounding_rate": sum(r.initial_verification.grounding_rate for r in results) / count,
            "fallback_count": sum(r.fallback for r in results),
            "verified_delivery_count": sum(r.verification.passed for r in results)}


def run(explanations: Path, predictions: Path, out: Path, *, per_slice: int, provider: str) -> dict:
    started = time.perf_counter()
    packs = sample_cases(load_evidence_packs(explanations, predictions), per_slice)
    template = Jinja2TemplateSARGenerator()
    guard = HallucinationGuard()
    llm = LLMSARGenerator(provider, template=template)
    baseline_runs, provider_runs, stress_runs, cases = [], [], [], []
    for pack in packs:
        target_id = pack.target.tx_id
        baseline = generate_verified(pack, template, guard=guard, template=template)
        proposed = generate_verified(pack, llm, guard=guard, template=template)
        baseline_runs.append(baseline)
        provider_runs.append(proposed)
        attacks = (adversarial_drafts(pack, baseline.draft)
                   if any(edge.from_node != edge.to_node for edge in pack.evidence_edges) else {})
        for attack, (mutated, expected_code) in attacks.items():
            adversary = LLMSARGenerator("mock", complete=lambda _prompt, draft=mutated: draft, template=template)
            rejected = generate_verified(pack, adversary, guard=guard, template=template)
            initial = rejected.initial_verification
            trial = {
                "tx_id": target_id, "attack": attack, "rejected": not initial.passed,
                "expected_violation_detected": expected_code in {item["code"] for item in initial.violations},
                "fallback_verified": rejected.fallback and rejected.verification.passed and rejected.draft == baseline.draft,
                "violations": initial.violations,
            }
            if attack == "fabricated_motif":
                trial["injected_motif"] = _fabricated_motif(pack)
            stress_runs.append(trial)
        cases.append({
            "payment_slice": _payment_slice(pack), "evidence_pack": pack.to_dict(),
            "baseline_verification": asdict(baseline.verification),
            "generator_used": proposed.generator_used, "fallback": proposed.fallback,
            "initial_verification": asdict(proposed.initial_verification),
            "verification": asdict(proposed.verification), "verified_sar_markdown": proposed.draft,
        })
    if not stress_runs:
        raise ValueError("Need at least one case with directed historical evidence for the stress test.")
    by_attack = {}
    for attack in sorted({item["attack"] for item in stress_runs}):
        trials = [item for item in stress_runs if item["attack"] == attack]
        by_attack[attack] = {"n": len(trials), **{key: sum(item[key] for item in trials)
                            for key in ("rejected", "expected_violation_detected", "fallback_verified")}}
    rejected = sum(item["rejected"] for item in stress_runs)
    fallback_count = sum(item["fallback_verified"] for item in stress_runs)
    summary = {
        "schema_version": 1,
        "inputs": {"m4_explanations": explanations.as_posix(), "m3_5_test_predictions": predictions.as_posix()},
        "sampling": {"n": len(packs), "by_payment_slice": {group: sum(_payment_slice(p) == group for p in packs)
                      for group in ("ACH", "non-ACH")}, "required_cases": list(EXAMPLE_IDS),
                     "rank_definition": "within the full Test queue for each UTC day by M3.5 priority_score"},
        "benchmark": {"jinja_template": {"renderer": template.renderer, **_rates(baseline_runs)},
                      "llm": {"provider": provider, **_rates(provider_runs)}},
        "adversarial_stress": {"n": len(stress_runs), "rejected": rejected,
                               "violation_detection_rate": rejected / len(stress_runs),
                               "verified_fallback_count": fallback_count,
                               "by_attack": by_attack, "trials": stress_runs},
        "examples": [f"sample_sars/tx_{tx_id}.md" for tx_id in EXAMPLE_IDS],
        "cases": cases,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    examples_dir = out / "sample_sars"
    examples_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        tx_id = case["evidence_pack"]["target"]["tx_id"]
        if tx_id in EXAMPLE_IDS:
            (examples_dir / f"tx_{tx_id}.md").write_text(case["verified_sar_markdown"], encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explanations", type=Path, default=Path("reports/v2/m4_explainability/sample_explanations.json"))
    parser.add_argument("--predictions", type=Path, default=Path("reports/v2/m3_gnn_real/gnn_preds_test.parquet"))
    parser.add_argument("--out", type=Path, default=Path("reports/v2/m5_copilot"))
    parser.add_argument("--per-slice", type=int, default=12)
    parser.add_argument("--provider", choices=("offline_grounded", "mock", "api"), default="offline_grounded")
    args = parser.parse_args()
    if args.per_slice < 10:
        parser.error("--per-slice must be at least 10 to benchmark 20 or more cases.")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        summary = run(args.explanations, args.predictions, args.out, per_slice=args.per_slice, provider=args.provider)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"M5: {exc}\n")
    stress = summary["adversarial_stress"]
    print(f"Verified {summary['sampling']['n']} Test cases; rejected {stress['rejected']}/{stress['n']} "
          f"stress drafts and verified {stress['verified_fallback_count']} fallbacks. Reports: {args.out}")
    if stress["verified_fallback_count"] != stress["n"] or any(
        group["expected_violation_detected"] != group["n"] for group in stress["by_attack"].values()
    ):
        parser.exit(1, "M5 stress test missed at least one expected violation or fallback.\n")


if __name__ == "__main__":
    main()

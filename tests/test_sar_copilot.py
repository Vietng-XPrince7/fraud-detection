"""Grounding, causality, fallback, and fully offline SAR integration tests."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.run_m5_copilot import EXAMPLE_IDS, adversarial_drafts, run
from src.copilot.evidence_builder import AlertMetadata, build_evidence_pack
from src.copilot.hallucination_guard import HallucinationGuard
from src.copilot.sar_generator import Jinja2TemplateSARGenerator, LLMSARGenerator, generate_verified
from src.triage.priority_ranker import compute_priority_score


def explanation(tx_id=100, payment_format="ACH"):
    def row(ident, src, dst, ts, amount, seq):
        return {"orig_tx_id": ident, "from_node": src, "to_node": dst, "amount_usd": amount,
                "ts_epoch": ts, "tx_seq": seq, "payment_format": payment_format, "importance_score": 0.7}

    edges = [row(10, "001_A", "002_B", 100, 100.25, 10), row(20, "002_B", "003_C", 200, 200.1, 20)]
    target = row(tx_id, "003_C", "004_D", 300, 500.0, tx_id)
    priority = float(compute_priority_score([0.1], [target["amount_usd"]])[0])
    return {"tx_id": tx_id, "target": target, "top_k_edges": edges, "priority_score": priority,
            "detected_patterns": {"STACK": [10, 20, tx_id]}, "explanation_status": "explained",
            "fidelity": {"by_k": [{"k": 20, "fidelity_plus": 0.02}], "empty_delta_probability": 0.07}}


def _metadata(row, rank=1):
    target = row["target"]
    return AlertMetadata(target["ts_epoch"], target["tx_seq"], target["payment_format"],
                         target["amount_usd"], 0.1, row["priority_score"], rank)


@pytest.fixture
def pack():
    record = explanation()
    return build_evidence_pack(record, _metadata(record))


def test_templates_pass_for_all_published_test_cases():
    root = Path(__file__).resolve().parents[1] / "reports" / "v2"
    explanations = json.loads((root / "m4_explainability" / "sample_explanations.json").read_text(encoding="utf-8"))
    raw = {case["tx_id"]: case for case in explanations}
    cases = json.loads((root / "m5_copilot" / "summary.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) >= 20
    assert {case["payment_slice"] for case in cases} == {"ACH", "non-ACH"}
    guard = HallucinationGuard()
    template = Jinja2TemplateSARGenerator()
    for case in cases:
        saved = case["evidence_pack"]
        target = saved["target"]
        alert = AlertMetadata(target["ts_epoch"], target["tx_seq"], target["payment_format"], target["amount_usd"],
                              saved["p_cal"], saved["priority_score"], saved["rank"])
        pack = build_evidence_pack(raw[target["tx_id"]], alert)
        for draft in (template.generate(pack), case["verified_sar_markdown"]):
            verdict = guard.verify(draft, pack)
            assert verdict.passed and verdict.grounding_rate == 1.0 and not verdict.violations


@pytest.mark.parametrize("attack", ["fabricated_tx_id", "reversed_flow", "inflated_amount", "fabricated_motif"])
def test_adversarial_claim_is_rejected_and_falls_back(pack, attack, caplog):
    template = Jinja2TemplateSARGenerator()
    trusted = template.generate(pack)
    adversarial, violation = adversarial_drafts(pack, trusted)[attack]
    assert adversarial != trusted
    provider = LLMSARGenerator("mock", complete=lambda _: adversarial)
    result = generate_verified(pack, provider, template=template)
    assert result.fallback and result.generator_used == template.name
    assert result.draft == trusted and result.verification.passed
    assert not result.initial_verification.passed
    assert result.initial_verification.grounding_rate < 1
    assert violation in {item["code"] for item in result.initial_verification.violations}
    assert violation in caplog.text


@pytest.mark.parametrize("original,replacement,code", [
    ("`1970-01-01T00:01:40Z` | ACH", "`1970-01-01T00:03:20Z` | ACH", "timestamp_mismatch"),
    ("$100.25 |", "$200.10 |", "amount_mismatch"),
    ("`001_A` | `002_B`", "`001_A` | `003_C`", "direction_mismatch"),
    ("`STACK` [tx:10], [tx:20], [tx:100]", "`STACK` [tx:10], [tx:100]", "motif_witness_mismatch"),
    ("Verify the cited transfers against the transaction ledger and confirm account ownership.",
     "The target is associated with account 999_UNKNOWN.", "unsupported_action"),
])
def test_tuple_claims_fail_on_mixed_values_and_extra_prose(pack, original, replacement, code):
    draft = Jinja2TemplateSARGenerator().generate(pack)
    mutated = draft.replace(original, replacement, 1)
    assert mutated != draft
    verdict = HallucinationGuard().verify(mutated, pack)
    assert not verdict.passed and code in {violation["code"] for violation in verdict.violations}


def test_display_amount_tolerance_and_python_template_fallback(pack, monkeypatch):
    monkeypatch.setattr("src.copilot.sar_generator.Environment", None)
    template = Jinja2TemplateSARGenerator()
    guard = HallucinationGuard()
    draft = template.generate(pack)
    assert template.renderer == "python_format" and guard.verify(draft, pack).passed
    assert guard.verify(draft.replace("$100.25", "$100.26"), pack).passed
    assert not guard.verify(draft.replace("$100.25", "$100.27"), pack).passed


def test_evidence_pack_groups_ids_and_drops_motifs_without_complete_witness():
    record = explanation()
    record["top_k_edges"].append(copy.deepcopy(record["top_k_edges"][0]))
    alert = _metadata(record)
    normal = build_evidence_pack(record, alert)
    pruned = build_evidence_pack(record, alert, top_k=1)
    assert [edge["orig_tx_id"] for edge in normal.to_dict()["evidence_edges"]] == [10, 20]
    assert len(pruned.evidence_edges) == 1 and not pruned.detected_motifs
    assert "contains no detected motif" in pruned.confidence_note
    assert HallucinationGuard().verify(Jinja2TemplateSARGenerator().generate(pruned), pruned).passed


@pytest.mark.parametrize("field", ["ts_epoch", "tx_seq"])
def test_evidence_pack_rejects_same_time_or_sequence(field):
    record = explanation()
    record["top_k_edges"][0][field] = record["target"][field]
    with pytest.raises(ValueError, match="strict past"):
        build_evidence_pack(record, _metadata(record))


def test_missing_history_and_provider_failure_fallback(monkeypatch):
    record = explanation()
    record.update(explanation_status="self_loop", top_k_edges=[], detected_patterns={})
    record["target"]["to_node"] = record["target"]["from_node"]
    record["fidelity"]["by_k"] = []
    pack = build_evidence_pack(record, _metadata(record))
    for key in ("SAR_API_URL", "SAR_MODEL", "SAR_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    delivered = generate_verified(pack, LLMSARGenerator("api"))
    assert delivered.fallback and delivered.verification.passed
    assert delivered.initial_verification.violations[0]["code"] == "generation_error"
    assert "unavailable" in delivered.draft and "self-loop" in delivered.draft


def test_configured_api_provider_uses_evidence_prompt_and_verifies_reply(pack, monkeypatch):
    from io import BytesIO

    template = Jinja2TemplateSARGenerator()
    reply = template.generate(pack)

    class StubOpener:
        def open(self, request, timeout):
            assert request.full_url == "https://example.invalid/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer test-token"
            assert timeout == 20
            payload = json.loads(request.data)
            assert payload["model"] == "test-model"
            prompt = payload["messages"][1]["content"]
            assert "[tx:<id>]" in prompt and '"ts_utc"' in prompt and '"orig_tx_id"' in prompt
            assert '"from_node": "001_A"' in prompt and '"amount_usd": 100.25' in prompt
            return BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8"))

    monkeypatch.setenv("SAR_API_URL", "https://example.invalid/v1/chat/completions")
    monkeypatch.setenv("SAR_API_KEY", "test-token")
    monkeypatch.setenv("SAR_MODEL", "test-model")
    monkeypatch.setattr("src.copilot.sar_generator.build_opener", lambda *_: StubOpener())
    delivered = generate_verified(pack, LLMSARGenerator("api"), template=template)
    assert delivered.verification.passed and not delivered.fallback and delivered.generator_used == "api"


def test_offline_benchmark_end_to_end_from_m4_and_m3_files(tmp_path, monkeypatch):
    for key in ("SAR_API_URL", "SAR_MODEL", "SAR_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    def reject_network(*args, **kwargs):
        pytest.fail("Offline generation attempted a network connection.")

    monkeypatch.setattr("src.copilot.sar_generator.build_opener", reject_network)
    ach_cases = [*EXAMPLE_IDS[:2], *range(200, 208)]
    wire_cases = [EXAMPLE_IDS[2], *range(300, 309)]
    items = [explanation(i, fmt) for fmt, ids in (("ACH", ach_cases), ("Wire", wire_cases)) for i in ids]
    predictions = []
    for item in items:
        target = item["target"]
        predictions.append({"tx_id": item["tx_id"], "tx_seq": target["tx_seq"], "ts_epoch": target["ts_epoch"],
                            "payment_format": target["payment_format"], "amount_paid_usd": target["amount_usd"], "p_cal": 0.1})
    predictions.append({**predictions[0], "tx_id": 1, "p_cal": 0.9})  # Higher rank outside the M4 sample.
    explanation_path = tmp_path / "sample_explanations.json"
    prediction_path = tmp_path / "gnn_preds_test.parquet"
    out = tmp_path / "m5"
    explanation_path.write_text(json.dumps(items), encoding="utf-8")
    pd.DataFrame(predictions).to_parquet(prediction_path, index=False)
    result = run(explanation_path, prediction_path, out, per_slice=10, provider="offline_grounded")
    assert min(case["evidence_pack"]["rank"] for case in result["cases"]) == 2
    assert all(result["benchmark"][key]["initial_pass_rate"] == 1 for key in ("jinja_template", "llm"))
    assert result["adversarial_stress"]["verified_fallback_count"] == 80
    assert len(list((out / "sample_sars").glob("*.md"))) == 3
    assert (out / "summary.json").is_file()

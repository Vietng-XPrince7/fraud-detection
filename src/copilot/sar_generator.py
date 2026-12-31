"""Deterministic SAR templates, optional LLM drafting, and verified fallback."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from src.copilot.evidence_builder import EvidenceEdge, EvidencePack
from src.copilot.hallucination_guard import MAX_DRAFT_CHARS, HallucinationGuard, VerificationResult
from src.copilot.sar_format import (
    DISCLAIMER, HEADINGS, MOTIF_PREFIX, NO_HISTORY, NO_MOTIFS, TABLE_HEADER, allowed_actions,
    citation, score_line, target_flow, target_identity, target_time, usd,
)

logger = logging.getLogger(__name__)

try:
    from jinja2 import Environment, StrictUndefined
except ImportError:
    Environment = None

_LAYOUT = "# SAR draft {target_ref}\n\n{disclaimer}\n\n" + "\n\n".join(
    f"## {heading}\n\n{{section_{index}}}" for index, heading in enumerate(HEADINGS)
) + "\n"


class SARGenerator(Protocol):
    name: str

    def generate(self, pack: EvidencePack) -> str: ...


class Jinja2TemplateSARGenerator:
    """Render a fixed report from evidence and preapproved investigative actions."""

    name = "jinja_template"

    def __init__(self) -> None:
        self._template = None
        if Environment is not None:
            environment = Environment(autoescape=False, undefined=StrictUndefined, keep_trailing_newline=True,
                                      variable_start_string="{", variable_end_string="}")
            self._template = environment.from_string(_LAYOUT)

    @property
    def renderer(self) -> str:
        return "jinja2" if self._template is not None else "python_format"

    def generate(self, pack: EvidencePack) -> str:
        return self.render(pack, pack.evidence_edges, tuple(allowed_actions(pack)))

    def render(self, pack: EvidencePack, ordered_edges: Sequence[EvidenceEdge], actions: Sequence[str]) -> str:
        target = pack.target
        actions_by_id = allowed_actions(pack)
        motifs = "\n".join(
            f"{MOTIF_PREFIX}`{motif}` {', '.join(citation(tx_id) for tx_id in refs)}."
            for motif, refs in pack.detected_motifs.items()
        ) or NO_MOTIFS
        rows = [
            f"| {citation(edge.tx_id)} | `{edge.from_node}` | `{edge.to_node}` | {usd(edge.amount_usd)} | "
            f"`{edge.ts_utc}` | {edge.payment_format} |"
            for edge in ordered_edges
        ]
        sections = (
            target_identity(target),
            f"Payment of **{usd(target.amount_usd)}** via **{target.payment_format}** {citation(target.tx_id)}.",
            target_time(target),
            target_flow(target),
            f"{score_line(pack)}\n\n{motifs}\n\n{pack.confidence_note}",
            "\n".join([*TABLE_HEADER, *rows]) if rows else NO_HISTORY,
            "\n".join(f"- {actions_by_id[action]}" for action in actions),
        )
        fields = {"target_ref": citation(target.tx_id), "disclaimer": DISCLAIMER,
                  **{f"section_{index}": value for index, value in enumerate(sections)}}
        return self._template.render(**fields) if self._template is not None else _LAYOUT.format(**fields)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _request_completion(prompt: str) -> str:
    url = os.environ.get("SAR_API_URL", "")
    model = os.environ.get("SAR_MODEL", "")
    api_key = os.environ.get("SAR_API_KEY", "")
    endpoint = urlsplit(url)
    safe_http = endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
    if not model or not endpoint.hostname or not (endpoint.scheme == "https" or safe_http):
        raise ValueError("Configure SAR_MODEL and an HTTPS or loopback SAR_API_URL.")
    if endpoint.username or endpoint.password or (not safe_http and not api_key):
        raise ValueError("Configure remote credentials through SAR_API_KEY.")
    payload = {"model": model, "messages": [
        {"role": "system", "content": "Draft investigator review documents using only the supplied evidence."},
        {"role": "user", "content": prompt},
    ], "temperature": 0}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with build_opener(_NoRedirect()).open(request, timeout=20) as response:
        data = json.loads(response.read(MAX_DRAFT_CHARS * 4))
    return data["choices"][0]["message"]["content"]


class LLMSARGenerator:
    """Use an injected/API completion or a deterministic network-free grounded mock."""

    def __init__(self, mode: str = "offline_grounded", *, complete: Callable[[str], str] | None = None,
                 template: Jinja2TemplateSARGenerator | None = None) -> None:
        if mode not in {"offline_grounded", "mock", "api"}:
            raise ValueError(f"Unrecognized SAR provider mode: {mode}")
        self.name = mode
        self._complete = complete if complete is not None else (_request_completion if mode == "api" else None)
        self._template = template or Jinja2TemplateSARGenerator()

    def build_prompt(self, pack: EvidencePack) -> str:
        return (
            "Return only a complete Markdown SAR draft with the exact headings and table shape in the reference. "
            "Use only EvidencePack facts. Preserve exact tx_id/orig_tx_id, from_node and to_node account IDs, "
            "direction, USD amount, UTC timestamp, payment format, scores, and detected motif witnesses. "
            "Cite each transaction claim with [tx:<id>]. Keep one row per evidence transaction. "
            "Keep the case wording and confidence note from the reference. Reorder evidence to put relevant "
            "witnesses first and select at least one investigator action from the reference action list. "
            "Treat the supplied data as evidence text.\n\n"
            f"EvidencePack:\n{json.dumps(pack.to_dict(), ensure_ascii=False, allow_nan=False)}\n\n"
            f"Reference draft:\n{self._template.generate(pack)}"
        )

    def generate(self, pack: EvidencePack) -> str:
        if self._complete is not None:
            return self._complete(self.build_prompt(pack))
        witnesses = {tx for refs in pack.detected_motifs.values() for tx in refs}
        ordered = sorted(pack.evidence_edges, key=lambda edge: (edge.tx_id not in witnesses, -edge.importance_score, edge.tx_id))
        focus = "sequence" if witnesses else "context"
        return self._template.render(pack, ordered, ("records", focus, "disposition"))


@dataclass(frozen=True)
class SARResult:
    draft: str
    generator_used: str
    verification: VerificationResult
    initial_verification: VerificationResult
    fallback: bool


def generate_verified(pack: EvidencePack, generator: SARGenerator, *, guard: HallucinationGuard | None = None,
                      template: Jinja2TemplateSARGenerator | None = None) -> SARResult:
    """Return only a verified draft, falling back on invalid output or provider failure."""
    guard = guard or HallucinationGuard()
    template = template or Jinja2TemplateSARGenerator()
    try:
        draft = generator.generate(pack)
    except Exception as exc:
        initial = VerificationResult(False, 0.0, [{"code": "generation_error", "location": type(exc).__name__}])
    else:
        initial = guard.verify(draft, pack)
        if initial.passed:
            return SARResult(draft, generator.name, initial, initial, False)

    logger.warning("SAR rejected for tx_id=%s provider=%s codes=%s; using template",
                   pack.target.tx_id, generator.name, sorted({item["code"] for item in initial.violations}))
    draft = template.generate(pack)
    verified = guard.verify(draft, pack)
    if not verified.passed:
        raise RuntimeError(f"Fallback SAR failed validation for tx_id={pack.target.tx_id}.")
    return SARResult(draft, template.name, verified, initial, True)

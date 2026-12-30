"""Calls the language model and refuses any answer that fails validation."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from scopeguard.llm.prompts import PROMPT_VERSION, build_prompt
from scopeguard.llm.providers import LLMError, LLMProvider
from scopeguard.models import Classification, LLMAssessment, Requirement, ScopeStatus, Signal

# Wording that would make the model's text read as a commercial commitment.
_COMMITMENT = re.compile(
    r"no (additional|extra|added) (cost|charge|fee)|free of charge|at no (cost|charge)|\bfor free\b"
    r"|\bwe(\s+will|'ll|\s+can|\s+shall)\s+(deliver|build|include|add|ship|complete)\b|\bguarantee[ds]?\b"
    r"|[$\u20ac\u00a3\u20b9]\s?\d|\b(rs\.?|usd|inr|eur|gbp)\s?\d|\d\s?(usd|inr|eur|gbp|rupees|dollars|euros)\b"
    r"|\b\d+\s*(person[- ]|man[- ])?(hours?|days?|weeks?)\s+of\s+(effort|work)\b"
    r"|\bby (next )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_MIN_QUOTE = 15


def _squash(text: str) -> str:
    return re.sub(r"[\s\"'\u201c\u201d\u2018\u2019]+", " ", text).strip().lower()


def extract_json(raw: str) -> dict:
    """Accept a bare object, optionally inside a code fence or with stray text around it."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("The model did not return a JSON object.")
    try:
        payload = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("The model returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise LLMError("The model did not return a JSON object.")
    return payload


def parse_assessment(raw: str, evidence: list[Requirement]) -> LLMAssessment:
    """Schema validation first, then grounding checks against the evidence that was supplied."""
    try:
        assessment = LLMAssessment.model_validate(extract_json(raw))
    except ValidationError as exc:
        field = ".".join(str(p) for p in exc.errors()[0]["loc"]) or "object"
        raise LLMError(f"The model's answer does not match the schema (field: {field}).") from exc

    supplied = {r.id: r for r in evidence}
    cited = [m.requirement_id for m in assessment.matched_requirements]
    if any(identifier not in supplied for identifier in cited):
        raise LLMError("The model cited a requirement that was not supplied.")

    if assessment.classification == Classification.IN_SCOPE:
        if not any(supplied[i].scope_status == ScopeStatus.APPROVED for i in cited):
            raise LLMError("The model said in scope without citing an approved requirement.")
        cited_text = _squash(
            " ".join(
                part
                for i in cited
                if supplied[i].scope_status == ScopeStatus.APPROVED
                for part in (supplied[i].title, supplied[i].description, *supplied[i].acceptance_criteria)
            )
        )
        fragments = [_squash(f).rstrip(".") for f in re.split(r"(?<=[.!?])\s+|\.\.\.|\n|;", assessment.scope_evidence)]
        quoted = [f for f in fragments if len(f) >= _MIN_QUOTE]
        if not quoted or any(f not in cited_text for f in quoted):
            raise LLMError("The model's quoted evidence does not appear in the cited requirement.")

    shown = [assessment.reason, assessment.recommended_action, *assessment.impact.areas]
    if any(_COMMITMENT.search(text) for text in shown):
        raise LLMError("The model's answer contained a commercial commitment.")
    return assessment


class LLMReasoner:
    def __init__(self, provider: LLMProvider, prompt_version: str = PROMPT_VERSION) -> None:
        self.provider = provider
        self.prompt_version = prompt_version

    def assess(self, request: str, evidence: list[Requirement], signals: list[Signal]) -> LLMAssessment:
        """One call per request. A failed or invalid answer raises LLMError."""
        prompt = build_prompt(request, evidence, signals, self.prompt_version)
        return parse_assessment(self.provider.complete(prompt.system, prompt.user), evidence)

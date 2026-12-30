"""Policy applied after any model: when a suggestion may stand, and when a person decides.

Guardrails can only move a result towards AMBIGUOUS and human review. They never
turn a result into IN_SCOPE or OUT_OF_SCOPE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scopeguard.classification.context import RequestContext
from scopeguard.models import Classification, Signal

# Findings that are incompatible with automatically accepting a request as in scope.
CONTRADICTS_IN_SCOPE = {
    "NEW_VARIANT": "it names something the matched requirement does not mention",
    "VALUE_CONFLICT": "it asks for a different value from the approved one",
    "EXCLUSION_MATCH": "the scope has an explicit exclusion that applies",
    "REMOVES_BEHAVIOUR": "it asks to remove or switch off something that was approved",
    "WIDENS_ACCESS": "it would widen who can see or do something",
    "PARTLY_UNSUPPORTED": "part of the request has no supporting requirement",
}


@dataclass
class Decision:
    classification: Classification
    needs_human_review: bool
    escalation_reasons: list[str] = field(default_factory=list)


def apply_guardrails(
    suggested: Classification,
    confidence: float,
    context: RequestContext,
    signals: list[Signal],
    threshold: float,
    extra_reasons: tuple[str, ...] = (),
) -> Decision:
    limits = context.thresholds
    codes = {s.code for s in signals}
    reasons = list(extra_reasons)

    if context.request.non_latin:
        reasons.append("The request is mostly in a non-Latin script.")
    if context.best_similarity < limits.weak_evidence and not codes & {"EXCLUSION_MATCH", "OPEN_ITEM_MATCH"}:
        reasons.append("Evidence is weak: nothing in the scope is clearly related to this request.")
    if confidence < threshold:
        reasons.append(f"Model score {confidence:.0%} is below the review threshold of {threshold:.0%}.")
    if "OPEN_ITEM_MATCH" in codes:
        reasons.append("It depends on an open item that has not been agreed.")
    if "NEGATED_REQUEST" in codes and suggested != Classification.AMBIGUOUS:
        reasons.append("The request says something is not wanted, and negation is not reliably understood.")
    if (
        "EXCLUSION_MATCH" in codes
        and context.best_similarity >= limits.conflict_support
        and not codes & {"NEW_VARIANT", "VALUE_CONFLICT"}
    ):
        reasons.append("The scope appears to both support and exclude this request.")
    if suggested == Classification.IN_SCOPE:
        clashes = [text for code, text in CONTRADICTS_IN_SCOPE.items() if code in codes]
        if clashes:
            reasons.append(f"The model leans in scope, but {' and '.join(clashes)}.")
        if context.best_similarity < limits.support:
            reasons.append("No approved requirement supports this strongly enough to call it in scope.")
        if "INJECTION_SUSPECTED" in codes:
            reasons.append("The text tries to instruct the classifier, so it cannot be accepted automatically.")

    final = Classification.AMBIGUOUS if reasons else suggested
    needs_review = bool(reasons) or final != Classification.IN_SCOPE or "INJECTION_SUSPECTED" in codes
    return Decision(classification=final, needs_human_review=needs_review, escalation_reasons=reasons)

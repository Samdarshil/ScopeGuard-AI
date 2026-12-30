"""RETRIEVE -> EVIDENCE -> REASON -> VALIDATE -> ESCALATE."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from scopeguard.changes.impact import assess_impact
from scopeguard.classification.combiner import HybridCombiner, describe, featurise
from scopeguard.classification.context import RequestContext, build_context
from scopeguard.classification.explain import clarifying_questions, compose_reason, recommended_action
from scopeguard.classification.guardrails import apply_guardrails
from scopeguard.classification.signals import clear_exclusion, detect_signals
from scopeguard.classification.training import train_reference_combiner
from scopeguard.config import Settings
from scopeguard.llm.providers import LLMError, build_provider
from scopeguard.llm.reasoner import LLMReasoner
from scopeguard.models import (
    AnalysisResult,
    Blueprint,
    Classification,
    Evidence,
    Impact,
    LLMAssessment,
    MatchedRequirement,
    Requirement,
    RetrievedRequirement,
    Signal,
)
from scopeguard.retrieval import Embedder, HybridRetriever, build_embedder
from scopeguard.utils.security import fingerprint, looks_like_injection, validate_request

log = logging.getLogger(__name__)

_SIDE_CODES = ("EXCLUSION_MATCH", "OPEN_ITEM_MATCH")
_FROM_SETTINGS = object()


class ScopeGuard:
    def __init__(
        self,
        blueprint: Blueprint,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        combiner: HybridCombiner | None = None,
        reasoner: LLMReasoner | None | object = _FROM_SETTINGS,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.blueprint = blueprint
        self.warnings: list[str] = []
        if suspects := [r.id for r in blueprint.requirements if looks_like_injection(r.full_text)]:
            self.warnings.append(
                f"Blueprint text in {', '.join(suspects[:5])} reads like an instruction to the classifier. "
                "It is treated as data only; check the document."
            )
        if embedder is None:
            embedder, warning = build_embedder(self.settings)
            if warning:
                self.warnings.append(warning)
        self.embedder = embedder
        self.retriever = HybridRetriever(blueprint, embedder)
        self.combiner = combiner or train_reference_combiner(embedder)
        if reasoner is _FROM_SETTINGS:
            reasoner = None
            try:
                if provider := build_provider(self.settings):
                    reasoner = LLMReasoner(provider)
            except LLMError as exc:
                self.warnings.append(f"The language model is not used: {exc}")
        self.reasoner: LLMReasoner | None = reasoner

    def analyze(self, text: str) -> AnalysisResult:
        clean = validate_request(text, self.settings.max_request_chars)

        # Retrieve, then observe.
        context = build_context(clean, self.retriever)
        signals = detect_signals(context)
        everything = sorted(context.approved + context.excluded + context.pending, key=lambda r: -r.score)
        evidence = self._evidence(context, signals, everything)

        # Reason: the local model always runs; the language model is optional.
        features = featurise(context, signals)
        scores = self.combiner.predict_proba(features)
        local = max(scores, key=scores.get)
        decided_by = "local model"
        if clear_exclusion(context):
            local, decided_by = Classification.OUT_OF_SCOPE, "explicit exclusion"
        suggested, confidence = local, scores[local]
        assessment, notices, disagreements = self._ask_llm(clean.text, context, signals, evidence, everything, local)
        if assessment:
            suggested, confidence = assessment.classification, assessment.confidence
            if not (decided_by == "explicit exclusion" and suggested == local):
                decided_by = "language model"

        # Validate and escalate. An exclusion written into the scope does not depend on a model score.
        threshold = 0.0 if decided_by == "explicit exclusion" else self.settings.confidence_threshold
        decision = apply_guardrails(suggested, confidence, context, signals, threshold, tuple(disagreements))
        final = decision.classification
        review = decision.needs_human_review or bool(notices)
        if assessment and assessment.needs_human_review:
            review = True

        matched = [
            MatchedRequirement(requirement_id=e.requirement_id, relevance=min(max(e.similarity, 0.0), 1.0))
            for e in evidence
        ]
        agrees = assessment is not None and final == assessment.classification
        if agrees and assessment.matched_requirements:
            matched = assessment.matched_requirements
            evidence = self._add_cited(evidence, matched, everything)

        requirements = [self.blueprint.get(m.requirement_id) for m in matched]
        if agrees:
            reason = assessment.reason
            impact = Impact(**assessment.impact.model_dump())
            action = assessment.recommended_action
        else:
            reason = compose_reason(final, suggested, evidence, signals)
            variant = next((s.message for s in signals if s.code == "NEW_VARIANT"), "")
            impact = assess_impact(final, requirements, variant)
            action = recommended_action(final, evidence)

        drivers = {
            describe(name, features): round(value, 2)
            for name, value in self.combiner.contributions(features, local)[:3]
            if value > 0
        }
        result = AnalysisResult(
            request=clean.text,
            normalized_request=context.stripped,
            classification=final,
            suggested_classification=suggested,
            confidence=round(confidence, 4),
            class_scores={str(k): round(v, 4) for k, v in scores.items()},
            matched_requirements=matched,
            evidence=evidence,
            retrieved=everything[: self.settings.top_k],
            reason=reason,
            signals=signals,
            impact=impact,
            recommended_action=action,
            needs_human_review=review,
            escalation_reasons=decision.escalation_reasons,
            notices=notices,
            score_drivers=drivers,
            clarifying_questions=clarifying_questions(evidence, signals) if final == Classification.AMBIGUOUS else [],
            decided_by=decided_by,
            mode="local+llm" if assessment else "local",
            model_info=self._model_info(),
            blueprint_name=self.blueprint.name,
            analyzed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        # Request text is never logged, only a fingerprint of it.
        log.info(
            "analysed request=%s result=%s score=%.2f review=%s mode=%s",
            fingerprint(clean.text), final, confidence, review, result.mode,
        )
        return result

    def _evidence(
        self, context: RequestContext, signals: list[Signal], everything: list[RetrievedRequirement]
    ) -> list[Evidence]:
        side_ids = [i for s in signals if s.code in _SIDE_CODES for i in s.requirement_ids]
        hits = [h for h in everything if h.requirement.id in side_ids]
        if context.best_similarity >= context.thresholds.weak_evidence:
            hits += context.anchors
        return [_to_evidence(h) for h in hits]

    def _add_cited(
        self, evidence: list[Evidence], matched: list[MatchedRequirement], everything: list[RetrievedRequirement]
    ) -> list[Evidence]:
        shown = {e.requirement_id for e in evidence}
        wanted = {m.requirement_id for m in matched} - shown
        return evidence + [_to_evidence(h) for h in everything if h.requirement.id in wanted]

    def _ask_llm(
        self,
        text: str,
        context: RequestContext,
        signals: list[Signal],
        evidence: list[Evidence],
        everything: list[RetrievedRequirement],
        local: Classification,
    ) -> tuple[LLMAssessment | None, list[str], list[str]]:
        """(validated assessment or None, notices, reasons to escalate)."""
        if self.reasoner is None:
            return None, [], []
        if not evidence or context.request.non_latin:
            return None, ["The language model was not called: there is no usable evidence to reason over."], []
        ids = list(
            dict.fromkeys(
                [e.requirement_id for e in evidence] + [h.requirement.id for h in everything[: self.settings.top_k]]
            )
        )[: self.settings.top_k + 3]
        supplied: list[Requirement] = [self.blueprint.get(i) for i in ids]
        try:
            assessment = self.reasoner.assess(text, supplied, signals)
        except LLMError as exc:
            log.warning("language model answer not used: %s", exc)
            return None, [f"The language model's answer was not used ({exc}) This result is from the local model."], []
        disagreements = []
        if {assessment.classification, local} == {Classification.IN_SCOPE, Classification.OUT_OF_SCOPE}:
            disagreements.append("The language model and the local model disagree between in scope and out of scope.")
        return assessment, [], disagreements

    def _model_info(self) -> dict[str, str]:
        info = {
            "embeddings": self.embedder.model_id,
            "local_classifier": f"logistic regression, {self.combiner.training_size} labelled examples",
            "language_model": "not configured",
        }
        if self.reasoner:
            info["language_model"] = f"{self.reasoner.provider.name}: {self.reasoner.provider.model}"
            info["prompt_version"] = self.reasoner.prompt_version
        return info


def _to_evidence(hit: RetrievedRequirement) -> Evidence:
    return Evidence(
        requirement_id=hit.requirement.id,
        title=hit.requirement.title,
        status=hit.requirement.scope_status,
        section_type=hit.requirement.section,
        excerpt=hit.best_passage,
        similarity=hit.similarity,
    )

"""Runs every method through the same labelled cases.

Development set: leave-one-out, so no case is ever predicted by a model that saw it.
Held-out set: everything is fitted on the whole development set, then scored once.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from scopeguard.classification.baselines import ThresholdBaseline, embedding_score, keyword_score
from scopeguard.classification.combiner import FEATURES, HybridCombiner
from scopeguard.classification.guardrails import apply_guardrails
from scopeguard.classification.training import Example, build_examples, fit_combiner, reference_retriever
from scopeguard.config import DATA_DIR, Settings
from scopeguard.dataset import load_cases
from scopeguard.evaluation.metrics import (
    bootstrap_interval,
    classification_metrics,
    ranking_metrics,
    safety_metrics,
)
from scopeguard.ingestion import load_blueprint
from scopeguard.llm.reasoner import LLMReasoner
from scopeguard.pipeline import ScopeGuard
from scopeguard.retrieval import Embedder, build_embedder

BLUEPRINT = DATA_DIR / "sample_blueprint.md"
DEVELOPMENT = DATA_DIR / "test_cases.json"
HOLDOUT = DATA_DIR / "holdout_cases.json"
SCENARIOS = DATA_DIR / "demo_scenarios.json"

MAJORITY = "Majority class (floor)"
KEYWORD = "A: keyword overlap"
EMBEDDING = "B: embedding similarity"
RETRIEVAL_ONLY = "Ablation: classifier without signals"
MODEL_ONLY = "Hybrid classifier, no guardrails"
FULL = "ScopeGuard (hybrid + guardrails)"
WITH_LLM = "ScopeGuard with language model"

# Feature columns that come from retrieval alone; the rest come from signal analysis.
_RETRIEVAL_COLUMNS = [list(FEATURES).index(n) for n in ("similarity", "coverage", "novelty", "brevity")]
SWEEP = (0.0, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9)


def _majority(train: list[Example]) -> str:
    labels = [str(e.case.expected_classification) for e in train]
    return max(sorted(set(labels)), key=labels.count)


def _fit_and_predict(train: list[Example], test: list[Example], guard: ScopeGuard, llm_guard: ScopeGuard | None):
    """Predictions of every method for ``test``, fitted on ``train`` only."""
    labels = [e.case.expected_classification for e in train]
    keyword = ThresholdBaseline().fit([keyword_score(e.context) for e in train], labels)
    similarity = ThresholdBaseline().fit([embedding_score(e.context) for e in train], labels)
    combiner: HybridCombiner = fit_combiner(train)
    matrix = np.vstack([e.features for e in train])
    ablation = _fit_subset(matrix, labels)
    guard.combiner = combiner
    if llm_guard:
        llm_guard.combiner = combiner

    rows = []
    for example in test:
        result = guard.analyze(example.case.request)
        row = {
            MAJORITY: _majority(train),
            KEYWORD: str(keyword.predict(keyword_score(example.context))),
            EMBEDDING: str(similarity.predict(embedding_score(example.context))),
            RETRIEVAL_ONLY: ablation(example.features),
            MODEL_ONLY: str(result.suggested_classification),
            FULL: str(result.classification),
        }
        detail = {"local": result}
        if llm_guard:
            detail["llm"] = llm_guard.analyze(example.case.request)
            row[WITH_LLM] = str(detail["llm"].classification)
        rows.append((example.case, row, detail))
    return rows


def _fit_subset(matrix: np.ndarray, labels) -> Callable[[np.ndarray], str]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(matrix[:, _RETRIEVAL_COLUMNS])
    model = LogisticRegression(class_weight="balanced", max_iter=5000).fit(
        scaler.transform(matrix[:, _RETRIEVAL_COLUMNS]), [str(x) for x in labels]
    )
    return lambda row: str(model.predict(scaler.transform(row[_RETRIEVAL_COLUMNS].reshape(1, -1)))[0])


def _summarise(rows) -> dict:
    truth = [str(case.expected_classification) for case, _, _ in rows]
    methods = {}
    for name in rows[0][1]:
        predicted = [row[name] for _, row, _ in rows]
        entry = classification_metrics(truth, predicted)
        entry.update(safety_metrics(truth, predicted))
        entry["accuracy_ci95"] = bootstrap_interval(truth, predicted, "accuracy")
        entry["macro_f1_ci95"] = bootstrap_interval(truth, predicted, "macro_f1")
        methods[name] = entry
    return methods


def _escalation(rows) -> dict:
    escalated, kept, review = [], [], 0
    for case, _, detail in rows:
        result = detail["local"]
        right = str(result.suggested_classification) == str(case.expected_classification)
        (escalated if result.escalation_reasons else kept).append(right)
        review += result.needs_human_review
    wrong_total = escalated.count(False) + kept.count(False)
    ambiguous = [detail["local"] for case, _, detail in rows if str(case.expected_classification) == "AMBIGUOUS"]
    return {
        "n": len(rows),
        "escalated": len(escalated),
        "human_review": review,
        "suggestion_accuracy_when_not_escalated": sum(kept) / len(kept) if kept else None,
        "suggestion_accuracy_when_escalated": sum(escalated) / len(escalated) if escalated else None,
        "wrong_suggestions": wrong_total,
        "wrong_suggestions_caught_by_escalation": escalated.count(False),
        "ambiguous_cases": len(ambiguous),
        "ambiguous_cases_sent_to_review": sum(r.needs_human_review for r in ambiguous),
        "ambiguous_cases_labelled_ambiguous": sum(str(r.classification) == "AMBIGUOUS" for r in ambiguous),
    }


def _retrieval(examples: list[Example]) -> dict:
    gold = [e.case.expected_requirement_ids for e in examples]
    orders = {"BM25 (lexical)": "lexical", "Embedding cosine": "similarity", "Hybrid (used)": "score"}
    report = {}
    for name, attribute in orders.items():
        rankings = [
            [
                r.requirement.id
                for r in sorted(
                    e.context.approved + e.context.excluded + e.context.pending,
                    key=lambda r: (-getattr(r, attribute), r.requirement.id),
                )
            ]
            for e in examples
        ]
        report[name] = ranking_metrics(rankings, gold)
    return report


def _sweep(rows, examples: list[Example]) -> list[dict]:
    """Re-apply the guardrails to the leave-one-out scores at different thresholds."""
    truth = [str(e.case.expected_classification) for e in examples]
    table = []
    for threshold in SWEEP:
        predicted, kept = [], []
        for (case, _, detail), example in zip(rows, examples, strict=True):
            result = detail["local"]
            applied = 0.0 if result.decided_by == "explicit exclusion" else threshold
            decision = apply_guardrails(
                result.suggested_classification, result.confidence, example.context, example.signals, applied
            )
            predicted.append(str(decision.classification))
            if not decision.escalation_reasons:
                kept.append(decision.classification == case.expected_classification)
        table.append(
            {
                "threshold": threshold,
                "macro_f1": classification_metrics(truth, predicted)["macro_f1"],
                "escalation_rate": 1 - len(kept) / len(examples),
                "accuracy_when_not_escalated": sum(kept) / len(kept) if kept else None,
                "unsafe_accept_count": safety_metrics(truth, predicted)["unsafe_accept_count"],
            }
        )
    return table


def _case_rows(rows) -> list[dict]:
    out = []
    for case, row, detail in rows:
        result = detail["local"]
        out.append(
            {
                "id": case.id,
                "request": case.request,
                "expected": str(case.expected_classification),
                "keyword": row[KEYWORD],
                "embedding": row[EMBEDDING],
                "suggested": row[MODEL_ONLY],
                "scopeguard": row[FULL],
                **({"with_llm": row[WITH_LLM]} if WITH_LLM in row else {}),
                "score": result.confidence,
                "matched": " ".join(m.requirement_id for m in result.matched_requirements),
                "expected_ids": " ".join(case.expected_requirement_ids),
                "escalation": " | ".join(result.escalation_reasons),
                "tags": " ".join(case.tags),
            }
        )
    return out


def run_evaluation(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    reasoner: LLMReasoner | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> dict:
    settings = settings or Settings.from_env()
    warning = ""
    if embedder is None:
        embedder, warning = build_embedder(settings)
    blueprint = load_blueprint(BLUEPRINT)
    retriever = reference_retriever(embedder)
    development = build_examples(load_cases(DEVELOPMENT), retriever)
    holdout = build_examples(load_cases(HOLDOUT), retriever) if HOLDOUT.is_file() else []

    combiner = fit_combiner(development)
    guard = ScopeGuard(blueprint, settings, embedder=embedder, combiner=combiner, reasoner=None)
    llm_guard = (
        ScopeGuard(blueprint, settings, embedder=embedder, combiner=combiner, reasoner=reasoner) if reasoner else None
    )

    progress(f"Leave-one-out over {len(development)} development cases")
    loo_rows = []
    for index, example in enumerate(development):
        train = development[:index] + development[index + 1 :]
        loo_rows += _fit_and_predict(train, [example], guard, llm_guard)

    holdout_rows = []
    if holdout:
        progress(f"Scoring {len(holdout)} held-out cases")
        holdout_rows = _fit_and_predict(development, holdout, guard, llm_guard)

    report = {
        "settings": {
            "embedding_model": embedder.model_id,
            "semantic": embedder.is_semantic,
            "confidence_threshold": settings.confidence_threshold,
            "warning": warning,
            "language_model": f"{reasoner.provider.name}: {reasoner.provider.model}" if reasoner else None,
        },
        "development": {
            "protocol": "leave-one-out",
            "n": len(development),
            "methods": _summarise(loo_rows),
            "escalation": _escalation(loo_rows),
            "retrieval": _retrieval(development),
            "threshold_sweep": _sweep(loo_rows, development),
            "cases": _case_rows(loo_rows),
        },
        "holdout": None,
        "model_weights": combiner.weights(),
    }
    if holdout_rows:
        report["holdout"] = {
            "protocol": "fitted on the development set only",
            "n": len(holdout),
            "methods": _summarise(holdout_rows),
            "escalation": _escalation(holdout_rows),
            "retrieval": _retrieval(holdout),
            "cases": _case_rows(holdout_rows),
        }

    scenario_guard = ScopeGuard(blueprint, settings, embedder=embedder, combiner=combiner, reasoner=None)
    report["scenarios"] = []
    for case in load_cases(SCENARIOS):
        result = scenario_guard.analyze(case.request)
        report["scenarios"].append(
            {
                "name": case.name,
                "request": case.request,
                "expected": str(case.expected_classification),
                "got": str(result.classification),
                "passed": result.classification == case.expected_classification,
            }
        )
    return report

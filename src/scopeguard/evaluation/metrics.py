"""Metrics. Pure functions, so they can be checked against hand-worked examples."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from scopeguard.models import Classification

LABELS = [c.value for c in Classification]


def confusion_matrix(truth: Sequence[str], predicted: Sequence[str]) -> list[list[int]]:
    """Rows are the true class, columns the predicted class, in LABELS order."""
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for t, p in zip(truth, predicted, strict=True):
        matrix[LABELS.index(str(t))][LABELS.index(str(p))] += 1
    return matrix


def classification_metrics(truth: Sequence[str], predicted: Sequence[str]) -> dict:
    """Accuracy plus per-class and macro precision, recall and F1.

    A class that was never predicted gets precision 0, so it still counts against
    the macro average.
    """
    if not truth:
        raise ValueError("No cases to score.")
    matrix = np.array(confusion_matrix(truth, predicted))
    per_class = {}
    for index, label in enumerate(LABELS):
        hit = matrix[index, index]
        claimed, actual = matrix[:, index].sum(), matrix[index, :].sum()
        precision = hit / claimed if claimed else 0.0
        recall = hit / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1), "support": int(actual)
        }
    return {
        "n": len(truth),
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "macro_precision": float(np.mean([v["precision"] for v in per_class.values()])),
        "macro_recall": float(np.mean([v["recall"] for v in per_class.values()])),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def safety_metrics(truth: Sequence[str], predicted: Sequence[str]) -> dict:
    """The two errors with a direct cost.

    unsafe_accept: new or unclear work called in scope (the team may do it unpaid).
    false_reject: committed work called out of scope (the client is wrongly told it is extra).
    """
    pairs = [(str(t), str(p)) for t, p in zip(truth, predicted, strict=True)]
    not_in = [p for t, p in pairs if t != "IN_SCOPE"]
    in_scope = [p for t, p in pairs if t == "IN_SCOPE"]
    return {
        "unsafe_accept_count": sum(p == "IN_SCOPE" for p in not_in),
        "unsafe_accept_rate": sum(p == "IN_SCOPE" for p in not_in) / len(not_in) if not_in else 0.0,
        "false_reject_count": sum(p == "OUT_OF_SCOPE" for p in in_scope),
        "false_reject_rate": sum(p == "OUT_OF_SCOPE" for p in in_scope) / len(in_scope) if in_scope else 0.0,
    }


def bootstrap_interval(
    truth: Sequence[str], predicted: Sequence[str], metric: str, resamples: int = 2000, seed: int = 13
) -> tuple[float, float]:
    """95% percentile interval. With this few cases it is wide, which is the point of showing it."""
    rng = np.random.default_rng(seed)
    truth, predicted = np.array([str(t) for t in truth]), np.array([str(p) for p in predicted])
    values = []
    for _ in range(resamples):
        sample = rng.integers(0, len(truth), len(truth))
        values.append(classification_metrics(list(truth[sample]), list(predicted[sample]))[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def ranking_metrics(rankings: Sequence[Sequence[str]], relevant: Sequence[Sequence[str]]) -> dict:
    """Retrieval quality over cases that have at least one relevant requirement."""
    pairs = [(list(r), set(g)) for r, g in zip(rankings, relevant, strict=True) if g]
    if not pairs:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "recall@5": 0.0, "mrr": 0.0}
    hit1 = [float(r[0] in gold) for r, gold in pairs]
    hit3 = [float(bool(gold & set(r[:3]))) for r, gold in pairs]
    recall5 = [len(gold & set(r[:5])) / len(gold) for r, gold in pairs]
    reciprocal = [next((1 / (i + 1) for i, item in enumerate(r) if item in gold), 0.0) for r, gold in pairs]
    return {
        "n": len(pairs),
        "hit@1": float(np.mean(hit1)),
        "hit@3": float(np.mean(hit3)),
        "recall@5": float(np.mean(recall5)),
        "mrr": float(np.mean(reciprocal)),
    }

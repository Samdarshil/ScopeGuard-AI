"""The two simpler methods the hybrid system has to beat.

Both reduce a request to one number and cut it into three classes with two
thresholds fitted on training data. They get the same text preprocessing as the
hybrid system, so the comparison isolates the decision method.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from scopeguard.classification.context import RequestContext, requirement_terms
from scopeguard.models import Classification


def keyword_score(context: RequestContext) -> float:
    """Baseline A: best share of the request's words found in any one approved requirement."""
    if not context.terms:
        return 0.0
    return max(
        (sum(t in requirement_terms(h.requirement) for t in context.terms) / len(context.terms)
         for h in context.approved),
        default=0.0,
    )


def embedding_score(context: RequestContext) -> float:
    """Baseline B: best cosine similarity to any approved requirement."""
    return context.best_similarity


class ThresholdBaseline:
    """score >= high is IN_SCOPE, score < low is OUT_OF_SCOPE, anything between is AMBIGUOUS."""

    def __init__(self) -> None:
        self.low = 0.0
        self.high = 1.0

    def fit(self, scores: Sequence[float], labels: Sequence[Classification]) -> "ThresholdBaseline":
        """Exhaustive search for the pair of cuts with the best training macro F1."""
        values = np.asarray(scores, dtype=float)
        points = np.unique(values)
        cuts = np.array([points[0] - 1e-6, *((points[:-1] + points[1:]) / 2), points[-1] + 1e-6])
        order = np.argsort(values, kind="stable")
        classes = [Classification.OUT_OF_SCOPE, Classification.AMBIGUOUS, Classification.IN_SCOPE]  # low to high
        onehot = np.array([[labels[i] == c for c in classes] for i in order], dtype=float)
        prefix = np.vstack([np.zeros(len(classes)), np.cumsum(onehot, axis=0)])  # class counts below a cut
        below = prefix[np.searchsorted(values[order], cuts, side="left")]

        low_index, high_index = np.triu_indices(len(cuts))
        # counts[pair, predicted class, true class]
        counts = np.stack(
            [below[low_index], below[high_index] - below[low_index], prefix[-1] - below[high_index]], axis=1
        )
        hits = np.diagonal(counts, axis1=1, axis2=2)
        sizes = counts.sum(axis=2) + prefix[-1]  # predicted + actual
        f1 = np.divide(2 * hits, sizes, out=np.zeros_like(hits), where=sizes > 0)
        best = int(np.argmax(f1.mean(axis=1)))
        self.low, self.high = float(cuts[low_index[best]]), float(cuts[high_index[best]])
        return self

    def predict(self, score: float) -> Classification:
        return _cut(score, self.low, self.high)


def _cut(score: float, low: float, high: float) -> Classification:
    if score >= high:
        return Classification.IN_SCOPE
    if score < low:
        return Classification.OUT_OF_SCOPE
    return Classification.AMBIGUOUS

"""The trained part of local mode: logistic regression over retrieval and signal features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scopeguard.classification.context import RequestContext
from scopeguard.models import Classification, Signal

FEATURES: dict[str, str] = {
    "similarity": "similarity to the best approved requirement",
    "coverage": "request words found in matched requirements",
    "novelty": "request words absent from the scope",
    "new_variant": "new channel, method, format or role named",
    "changes_approved": "approved value or behaviour changed",
    "vague": "vague wording",
    "exclusion": "explicit exclusion matched",
    "open_item": "open item matched",
    "defect": "reads as a defect report",
    "brevity": "little concrete content",
}
_FLAGS = {"new_variant", "changes_approved", "vague", "exclusion", "open_item", "defect"}
CLASSES = [Classification.IN_SCOPE, Classification.OUT_OF_SCOPE, Classification.AMBIGUOUS]
C_REGULARISATION = 1.0


def describe(name: str, features: np.ndarray) -> str:
    """A feature with its value, so "vague wording: no" is not mistaken for its presence."""
    value = features[list(FEATURES).index(name)]
    if name in _FLAGS:
        shown = "yes" if value else "no"
    elif name == "brevity":
        shown = f"{round(1 / value - 1)} meaningful words"
    else:
        shown = f"{value:.2f}"
    return f"{FEATURES[name]}: {shown}"


def featurise(context: RequestContext, signals: list[Signal]) -> np.ndarray:
    codes = {s.code for s in signals}
    values = {
        "similarity": context.best_similarity,
        "coverage": context.coverage,
        "novelty": context.novelty,
        "new_variant": float("NEW_VARIANT" in codes),
        "changes_approved": float(bool(codes & {"VALUE_CONFLICT", "CHANGES_APPROVED_BEHAVIOUR"})),
        "vague": float("VAGUE_WORDING" in codes),
        "exclusion": float("EXCLUSION_MATCH" in codes),
        "open_item": float("OPEN_ITEM_MATCH" in codes),
        "defect": float("DEFECT_REPORT" in codes),
        "brevity": 1.0 / (1.0 + len(context.terms)),
    }
    return np.array([values[name] for name in FEATURES], dtype=np.float64)


class HybridCombiner:
    """Small multinomial logistic regression, chosen because every weight can be inspected."""

    def __init__(self, c: float = C_REGULARISATION) -> None:
        self._scaler = StandardScaler()
        self._model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
        self.training_size = 0

    def fit(self, features: np.ndarray, labels: list[Classification]) -> "HybridCombiner":
        missing = [c for c in CLASSES if c not in labels]
        if missing:
            raise ValueError(f"Training data has no examples of: {', '.join(missing)}")
        self._model.fit(self._scaler.fit_transform(features), [str(label) for label in labels])
        self.training_size = len(labels)
        return self

    def predict_proba(self, features: np.ndarray) -> dict[Classification, float]:
        row = self._model.predict_proba(self._scaler.transform(features.reshape(1, -1)))[0]
        by_label = dict(zip(self._model.classes_, row))
        return {c: float(by_label[str(c)]) for c in CLASSES}

    def contributions(self, features: np.ndarray, label: Classification) -> list[tuple[str, float]]:
        """How much each feature pushed towards ``label``, strongest first."""
        scaled = self._scaler.transform(features.reshape(1, -1))[0]
        weights = self._model.coef_[list(self._model.classes_).index(str(label))]
        pairs = [(name, float(w * v)) for name, w, v in zip(FEATURES, weights, scaled)]
        return sorted(pairs, key=lambda p: -p[1])

    def weights(self) -> dict[str, dict[str, float]]:
        return {
            str(label): {name: round(float(w), 3) for name, w in zip(FEATURES, row)}
            for label, row in zip(self._model.classes_, self._model.coef_)
        }

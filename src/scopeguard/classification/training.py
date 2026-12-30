"""Fit the combiner on the labelled development set.

The combiner is always fitted against the reference blueprint the labels were
written for. It only sees blueprint-independent features, so it can then be
applied to another blueprint, although its accuracy there is unmeasured.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scopeguard.classification.combiner import HybridCombiner, featurise
from scopeguard.classification.context import RequestContext, build_context
from scopeguard.classification.signals import detect_signals
from scopeguard.config import DATA_DIR
from scopeguard.dataset import LabelledCase, load_cases
from scopeguard.ingestion import load_blueprint
from scopeguard.models import Signal
from scopeguard.retrieval import Embedder, HybridRetriever
from scopeguard.utils.security import validate_request

REFERENCE_BLUEPRINT = DATA_DIR / "sample_blueprint.md"
DEVELOPMENT_CASES = DATA_DIR / "test_cases.json"


@dataclass
class Example:
    case: LabelledCase
    context: RequestContext
    signals: list[Signal]
    features: np.ndarray


def build_examples(cases: list[LabelledCase], retriever: HybridRetriever) -> list[Example]:
    examples = []
    for case in cases:
        context = build_context(validate_request(case.request), retriever)
        signals = detect_signals(context)
        examples.append(Example(case, context, signals, featurise(context, signals)))
    return examples


def fit_combiner(examples: list[Example]) -> HybridCombiner:
    return HybridCombiner().fit(
        np.vstack([e.features for e in examples]), [e.case.expected_classification for e in examples]
    )


def reference_retriever(embedder: Embedder) -> HybridRetriever:
    return HybridRetriever(load_blueprint(REFERENCE_BLUEPRINT), embedder)


@lru_cache(maxsize=4)
def train_reference_combiner(embedder: Embedder) -> HybridCombiner:
    """Takes well under a second once requirement embeddings are cached."""
    return fit_combiner(build_examples(load_cases(DEVELOPMENT_CASES), reference_retriever(embedder)))

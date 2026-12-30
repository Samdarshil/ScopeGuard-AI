"""Hybrid retrieval: passage-level semantic similarity plus BM25."""

from __future__ import annotations

import numpy as np

from scopeguard.models import Blueprint, RetrievedRequirement, ScopeStatus
from scopeguard.retrieval.embeddings import CachedEmbedder, Embedder
from scopeguard.retrieval.lexical import BM25
from scopeguard.utils.text import normalize, strip_framing

SEMANTIC_WEIGHT = 0.75


class HybridRetriever:
    def __init__(self, blueprint: Blueprint, embedder: Embedder, semantic_weight: float = SEMANTIC_WEIGHT) -> None:
        self.blueprint = blueprint
        clone = getattr(embedder, "clone", None)
        self.embedder = embedder = clone() if clone else embedder
        self.semantic_weight = semantic_weight
        passages: list[str] = []
        excerpts: list[str] = []
        owners: list[int] = []
        for index, requirement in enumerate(blueprint.requirements):
            for text, excerpt in requirement.passages():
                passages.append(text)
                excerpts.append(excerpt)
                owners.append(index)
        embedder.fit(passages)
        self._excerpts = excerpts
        self._owners = np.array(owners)
        self._vectors = (
            embedder.embed(passages, persist=True) if isinstance(embedder, CachedEmbedder) else embedder.embed(passages)
        )
        self._bm25 = BM25([r.full_text for r in blueprint.requirements])

    def score_all(self, query: str) -> list[RetrievedRequirement]:
        """Every requirement, scored, best first."""
        prepared = strip_framing(normalize(query))
        similarities = self._vectors @ self.embedder.embed([prepared])[0]
        lexical = self._bm25.scores(prepared)
        results = []
        for index, requirement in enumerate(self.blueprint.requirements):
            positions = np.flatnonzero(self._owners == index)
            best = positions[int(np.argmax(similarities[positions]))]
            similarity = float(np.clip(similarities[best], -1.0, 1.0))
            results.append(
                RetrievedRequirement(
                    requirement=requirement,
                    similarity=round(similarity, 4),
                    lexical=round(lexical[index], 4),
                    score=round(self.semantic_weight * similarity + (1 - self.semantic_weight) * lexical[index], 4),
                    best_passage=self._excerpts[best],
                )
            )
        results.sort(key=lambda r: (-r.score, r.requirement.id))
        return results

    def search(self, query: str, top_k: int = 5, status: ScopeStatus | None = None) -> list[RetrievedRequirement]:
        results = self.score_all(query)
        if status is not None:
            results = [r for r in results if r.requirement.scope_status == status]
        return results[:top_k]

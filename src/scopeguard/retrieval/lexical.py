"""Okapi BM25 over requirement text, normalised to 0..1."""

from __future__ import annotations

import math
from collections import Counter

from scopeguard.utils.text import content_terms, normalize

K1 = 1.4
B = 0.6


class BM25:
    def __init__(self, documents: list[str]) -> None:
        self._docs = [Counter(_terms(d)) for d in documents]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._average = (sum(self._lengths) / len(self._lengths)) if self._docs else 1.0
        total = len(self._docs)
        frequency = Counter(term for d in self._docs for term in d)
        self._idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}
        self._unseen_idf = math.log(1 + (total + 0.5) / 0.5)

    def scores(self, query: str) -> list[float]:
        """Score per document as a share of the best score this query could reach.

        Query words that appear nowhere in the blueprint count against every
        document, so a request about something new scores low.
        """
        terms = content_terms(normalize(query))
        ideal = sum(self._idf.get(t, self._unseen_idf) for t in terms) * (K1 + 1)
        if not ideal:
            return [0.0] * len(self._docs)
        results = []
        for counts, length in zip(self._docs, self._lengths):
            norm = K1 * (1 - B + B * length / self._average)
            score = sum(
                self._idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm) for t in terms if t in counts
            )
            results.append(min(score / ideal, 1.0))
        return results


def _terms(text: str) -> list[str]:
    # Unlike content_terms, keeps repeats so term frequency still counts.
    out: list[str] = []
    for sentence in normalize(text).split("."):
        out.extend(content_terms(sentence))
    return out

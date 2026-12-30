"""Everything known about one request before any decision is made."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from scopeguard.models import Requirement, RetrievedRequirement, ScopeStatus
from scopeguard.retrieval import HybridRetriever
from scopeguard.utils.security import CleanRequest
from scopeguard.utils.text import content_terms, is_hinglish, normalize, strip_framing

ANCHOR_RATIO = 0.85  # requirements scoring close to the best one are read together with it
MAX_ANCHORS = 3
# Where one request asks for two things: "add X and also Y", "X. Y", "X plus Y".
_PART_BREAK = re.compile(
    r"\b(?:and also|and then|and additionally|as well as|along with|on top of that|plus)\b|;|(?<=[.?!])\s+"
    r"|\band\b(?=\s+(?:also|let|allow|make|add|send|give|show|enable|support|email|notify|create|include|offer)\b)"
)


@lru_cache(maxsize=4096)
def _terms_of(texts: tuple[str, ...]) -> frozenset[str]:
    return frozenset(term for text in texts for term in content_terms(normalize(text)))


def requirement_terms(requirement: Requirement) -> frozenset[str]:
    return _terms_of(tuple(text for text, _ in requirement.passages()))


@dataclass(frozen=True)
class Thresholds:
    """Similarity cut-offs. Cosine values are not comparable across embedding models."""

    weak_evidence: float  # nothing in the scope is related below this
    support: float  # minimum similarity before IN_SCOPE can stand on its own
    strong_side: float  # an exclusion or open item this similar is a match by itself
    term_side: float  # ...or this similar, if it also shares a distinctive word
    conflict_support: float  # approved support this strong beside an exclusion is a conflict


SEMANTIC_THRESHOLDS = Thresholds(
    weak_evidence=0.22, support=0.35, strong_side=0.45, term_side=0.25, conflict_support=0.60
)
LEXICAL_THRESHOLDS = Thresholds(
    weak_evidence=0.06, support=0.12, strong_side=0.25, term_side=0.06, conflict_support=0.35
)


@dataclass
class RequestContext:
    request: CleanRequest
    normalized: str
    stripped: str  # normalised, with "it's just a small change" framing removed
    terms: list[str]
    hinglish: bool
    approved: list[RetrievedRequirement]  # best first
    excluded: list[RetrievedRequirement]
    pending: list[RetrievedRequirement]
    anchors: list[RetrievedRequirement]  # the approved requirements the request is judged against
    approved_vocabulary: set[str]
    thresholds: Thresholds
    unsupported_parts: list[str] = field(default_factory=list)  # of a request that asks for several things

    @property
    def best_similarity(self) -> float:
        return max((r.similarity for r in self.approved), default=0.0)

    @property
    def coverage(self) -> float:
        """Share of the request's meaningful words found in the anchor requirements."""
        if not self.terms:
            return 0.0
        found: set[str] = set()
        for hit in self.anchors:
            found |= requirement_terms(hit.requirement)
        return sum(t in found for t in self.terms) / len(self.terms)

    @property
    def unseen_terms(self) -> list[str]:
        return [t for t in self.terms if t not in self.approved_vocabulary]

    @property
    def novelty(self) -> float:
        return len(self.unseen_terms) / len(self.terms) if self.terms else 0.0


def _unsupported_parts(stripped: str, retriever: HybridRetriever, support: float) -> list[str]:
    """Parts with no approved support in a request where another part has it.

    A whole-request similarity hides these: the supported half carries the score.
    """
    parts = [part.strip(" ,.?!") for part in _PART_BREAK.split(stripped)]
    parts = [part for part in parts if len(content_terms(part)) >= 2]
    if len(parts) < 2:
        return []
    weak = [
        part
        for part in parts
        if max(
            (r.similarity for r in retriever.score_all(part) if r.requirement.scope_status == ScopeStatus.APPROVED),
            default=0.0,
        )
        < support
    ]
    return weak if len(weak) < len(parts) else []


def build_context(request: CleanRequest, retriever: HybridRetriever) -> RequestContext:
    scored = retriever.score_all(request.text)
    by_status = {status: [r for r in scored if r.requirement.scope_status == status] for status in ScopeStatus}
    approved = by_status[ScopeStatus.APPROVED]
    anchors = [r for r in approved if r.score >= approved[0].score * ANCHOR_RATIO][:MAX_ANCHORS] if approved else []

    vocabulary: set[str] = set()
    for requirement in retriever.blueprint.by_status(ScopeStatus.APPROVED):
        vocabulary |= requirement_terms(requirement)

    normalized = normalize(request.text)
    stripped = strip_framing(normalized)
    thresholds = SEMANTIC_THRESHOLDS if retriever.embedder.is_semantic else LEXICAL_THRESHOLDS
    return RequestContext(
        request=request,
        normalized=normalized,
        stripped=stripped,
        terms=content_terms(stripped),
        hinglish=is_hinglish(request.text),
        approved=approved,
        excluded=by_status[ScopeStatus.EXCLUDED],
        pending=by_status[ScopeStatus.PENDING],
        anchors=anchors,
        approved_vocabulary=vocabulary,
        thresholds=thresholds,
        unsupported_parts=_unsupported_parts(stripped, retriever, thresholds.support),
    )

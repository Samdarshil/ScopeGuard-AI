"""Typed data contracts shared by every stage of the pipeline."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Classification(StrEnum):
    IN_SCOPE = "IN_SCOPE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    AMBIGUOUS = "AMBIGUOUS"


class ScopeStatus(StrEnum):
    APPROVED = "approved"
    EXCLUDED = "excluded"  # explicitly out of scope
    PENDING = "pending"  # open item, not yet agreed


class SectionType(StrEnum):
    """What the document says about an item. ScopeStatus is what that means for a decision."""

    INCLUDED = "INCLUDED"
    EXCLUDED = "EXCLUDED"
    OPEN = "OPEN"
    OPTIONAL = "OPTIONAL"  # paid or add-on: not part of the current scope
    ASSUMPTION = "ASSUMPTION"
    UNKNOWN = "UNKNOWN"  # notes, future ideas: nothing says it was agreed


ID_PATTERN = r"^[A-Z]{2,8}-[A-Z0-9]{1,8}$"


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=ID_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    category: str = "general"
    acceptance_criteria: list[str] = Field(default_factory=list)
    scope_status: ScopeStatus = ScopeStatus.APPROVED
    source: str = ""
    section_type: SectionType | None = None  # None: derived from scope_status

    @property
    def section(self) -> SectionType:
        if self.section_type:
            return self.section_type
        return {"approved": SectionType.INCLUDED, "excluded": SectionType.EXCLUDED}.get(
            self.scope_status, SectionType.OPEN
        )

    @property
    def full_text(self) -> str:
        return " ".join(part for part in (self.title, self.description, *self.acceptance_criteria) if part)

    def passages(self) -> list[tuple[str, str]]:
        """(text to embed, verbatim excerpt) pairs, so a match on one criterion can be quoted."""
        head = self.description or self.title
        pairs = [(f"{self.title}. {self.description}".strip(), head)]
        pairs += [(f"{self.title}: {criterion}", criterion) for criterion in self.acceptance_criteria]
        return pairs


class Blueprint(BaseModel):
    name: str
    source: str
    requirements: list[Requirement]

    def by_status(self, status: ScopeStatus) -> list[Requirement]:
        return [r for r in self.requirements if r.scope_status == status]

    def get(self, requirement_id: str) -> Requirement:
        for requirement in self.requirements:
            if requirement.id == requirement_id:
                return requirement
        raise KeyError(requirement_id)


class RetrievedRequirement(BaseModel):
    requirement: Requirement
    similarity: float  # cosine similarity of the best passage
    lexical: float  # BM25, normalised to 0..1
    score: float  # fused ranking score
    best_passage: str  # verbatim excerpt that matched best


SignalDirection = Literal["IN_SCOPE", "OUT_OF_SCOPE", "AMBIGUOUS", "INFO"]


class Signal(BaseModel):
    code: str
    message: str
    direction: SignalDirection
    requirement_ids: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    requirement_id: str
    title: str
    status: ScopeStatus
    section_type: SectionType = SectionType.INCLUDED
    excerpt: str
    similarity: float


class MatchedRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requirement_id: str
    relevance: float = Field(ge=0.0, le=1.0)


class Impact(BaseModel):
    model_config = ConfigDict(extra="ignore")

    areas: list[str] = Field(default_factory=list, max_length=12)
    estimated_complexity: Literal["low", "medium", "high", "unknown"] = "unknown"


class LLMAssessment(BaseModel):
    """What the language model must return. Anything that fails this is discarded."""

    model_config = ConfigDict(extra="ignore")

    classification: Classification
    confidence: float = Field(ge=0.0, le=1.0, strict=False)
    matched_requirements: list[MatchedRequirement] = Field(max_length=10)
    reason: str = Field(min_length=1, max_length=1200)
    scope_evidence: str = Field(max_length=2000)
    impact: Impact
    recommended_action: str = Field(min_length=1, max_length=600)
    needs_human_review: bool


class AnalysisResult(BaseModel):
    request: str
    normalized_request: str
    classification: Classification
    suggested_classification: Classification  # before guardrails
    confidence: float  # model score for the suggested class; not a calibrated probability
    class_scores: dict[str, float]
    matched_requirements: list[MatchedRequirement]
    evidence: list[Evidence]
    retrieved: list[RetrievedRequirement]
    reason: str
    signals: list[Signal]
    impact: Impact
    recommended_action: str
    needs_human_review: bool
    escalation_reasons: list[str] = Field(default_factory=list)  # why the result became AMBIGUOUS
    notices: list[str] = Field(default_factory=list)  # other things a reviewer should know
    score_drivers: dict[str, float] = Field(default_factory=dict)  # local model: what raised the score
    clarifying_questions: list[str] = Field(default_factory=list)
    decided_by: Literal["local model", "explicit exclusion", "language model"] = "local model"
    mode: Literal["local", "local+llm"] = "local"
    model_info: dict[str, str] = Field(default_factory=dict)
    blueprint_name: str = ""
    analyzed_at: str = ""
    approval_status: Literal["PENDING_REVIEW"] = "PENDING_REVIEW"  # a model result is never approved

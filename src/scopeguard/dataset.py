"""Labelled change requests."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from scopeguard.models import Classification


class LabelledCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    request: str = Field(min_length=1)
    expected_classification: Classification
    expected_requirement_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    tags: list[str] = Field(default_factory=list)
    name: str = ""


def load_cases(path: str | Path) -> list[LabelledCase]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        cases = [LabelledCase.model_validate(item) for item in payload]
    except ValidationError as exc:
        raise ValueError(f"Invalid case file {path}: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate case IDs in {path}")
    return cases

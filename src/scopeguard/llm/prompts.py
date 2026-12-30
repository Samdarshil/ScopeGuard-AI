"""Builds prompts from the versioned files in ``prompts/<version>/``.

Instructions, schema and examples form the system prompt. Retrieved evidence,
observations and the client's request are separate, escaped JSON blocks in the
user message, so none of them can close a block or pose as instructions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from scopeguard.models import Requirement, Signal

PROMPT_DIR = Path(__file__).parent / "prompts"
PROMPT_VERSION = "v1"


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str


def _data_block(tag: str, payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, indent=1).replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<{tag}>\n{encoded}\n</{tag}>"


def evidence_payload(requirements: list[Requirement]) -> list[dict]:
    return [
        {
            "id": r.id,
            "status": r.scope_status.value,
            "title": r.title,
            "description": r.description,
            "acceptance_criteria": r.acceptance_criteria,
        }
        for r in requirements
    ]


@lru_cache(maxsize=4)
def system_prompt(version: str = PROMPT_VERSION) -> str:
    folder = PROMPT_DIR / version
    instructions = (folder / "system.md").read_text(encoding="utf-8").strip()
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    examples = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    rendered = []
    for number, example in enumerate(examples, 1):
        rendered.append(
            f"Example {number}\n"
            + _data_block("approved_scope_evidence", example["evidence"])
            + "\n"
            + _data_block("client_request", example["request"])
            + "\nAnswer:\n"
            + json.dumps(example["response"], ensure_ascii=False)
        )
    return (
        f"{instructions}\n\n<output_schema>\n{json.dumps(schema)}\n</output_schema>\n\n"
        "<examples>\n" + "\n\n".join(rendered) + "\n</examples>"
    )


def build_prompt(
    request: str, evidence: list[Requirement], signals: list[Signal], version: str = PROMPT_VERSION
) -> Prompt:
    observations = [{"code": s.code, "detail": s.message} for s in signals]
    user = "\n\n".join(
        [
            _data_block("approved_scope_evidence", evidence_payload(evidence)),
            _data_block("automated_observations", observations),
            _data_block("client_request", request),
            "Return only the JSON object.",
        ]
    )
    return Prompt(version=version, system=system_prompt(version), user=user)

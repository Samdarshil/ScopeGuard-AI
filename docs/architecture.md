# Architecture

The parser gives each requirement a `section_type` (what the document says) and a `scope_status` (what that means for a decision): optional items count as excluded; open, assumption and unknown items count as pending. Every result carries `approval_status: PENDING_REVIEW`.

RETRIEVE, EVIDENCE, REASON, VALIDATE, ESCALATE. One Python package and one Streamlit script; no services.

| Stage | Module | Notes |
|---|---|---|
| Ingest | `ingestion/parser.py` | Headings, bullets or "shall/must" sentences. Generated IDs are content hashes, so editing one line does not renumber others. "Out of Scope" and "Open Items" sections set status |
| Store | `models/schemas.py` | `Requirement`: id, title, description, category, acceptance_criteria, scope_status, source. In memory; exportable as JSON |
| Index | `retrieval/` | Each description and criterion is a passage, so a match can be quoted. Only requirement vectors are cached to disk |
| Observe | `classification/signals.py` | Each finding has a code, a direction and requirement IDs |
| Decide | `classification/combiner.py` | Logistic regression trained at startup on `data/test_cases.json` |
| Reason (optional) | `llm/` | Prompt files in `llm/prompts/v1/` |
| Validate | `llm/reasoner.py`, `classification/guardrails.py` | |
| Draft | `changes/` | Templates only |

## LLM validation

An answer is discarded, and the local result used, if it: is not the required JSON; cites an ID that was not supplied; says IN_SCOPE without an approved citation and a verbatim quote; or contains commitment or pricing wording. If the two models disagree between IN and OUT, the result is AMBIGUOUS. The wording filter is a pattern list and best-effort only.

## Choices

* ONNX instead of PyTorch: same model, much smaller install.
* A linear model instead of a larger one: 62 examples, and the weights can be audited.
* No vector database: a blueprint is at most 500 requirements.

## Cost

Local mode has no per-request fee. LLM mode makes at most one call per request, none when there is no usable evidence, and sends only a few requirements. Production options: cache identical requests, call the model only for uncertain cases, use a smaller model for clear ones. Measure before choosing.

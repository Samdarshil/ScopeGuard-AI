# ScopeGuard

Checks a client's change request against an approved project scope, shows the evidence, and hands the decision to a person.
A proof of concept, built for an AI/ML internship assessment.

**Status, plainly:** evidence retrieval works well; the offline classifier does not work well enough to trust. On 40 unseen requests it was right 50% of the time. Every result requires human approval. The optional language-model mode is implemented and tested against fakes, but has never been run against a real model.

![Analysis screen](docs/images/analysis.png)

## Problem

Clients ask for changes in passing ("just add Google login, same thing really"). Someone has to check each one against what was agreed. If that check is skipped, extra work is absorbed silently; if it is done from memory, it is inconsistent.

This is a proposed solution to a common delivery problem. It is **not** a claim that Cynbit Technologies has a measured scope-creep problem, and it uses no Cynbit or customer data.

## Why ScopeGuard

* Answers are tied to numbered requirements you can read, not to what products "usually" include.
* Explicit exclusions and open items are first-class. Section headings carry meaning: included, excluded, open, optional or add-on, assumption, and unknown (notes, future ideas). A nested section can restrict its parent's status but never loosen it. A heading with no scope wording inherits, and counts as included at the top level.
* Unclear cases are called AMBIGUOUS, with questions to ask.
* It drafts change requests without inventing prices, effort or dates.

## Architecture

```
blueprint -> parser -> requirements with stable IDs -> passage embeddings (cached)
request   -> validate -> retrieve (cosine + BM25) -> signals -> classify -> guardrails -> recommendation -> human
                                                                  ^ optional LLM (evidence only, validated output)
```

Details: [docs/architecture.md](docs/architecture.md).

## Features

* Markdown, text or JSON blueprints.
* IN_SCOPE / OUT_OF_SCOPE / AMBIGUOUS with matched requirements, verbatim excerpts, reasons, signals and a model score.
* Guardrails that can only move a result towards AMBIGUOUS.
* Impact checklist, change request draft, reviewer decision and downloadable decision log.
* Runs offline with no API key.

## AI/ML approach

| Step | Method |
|---|---|
| Embeddings | all-MiniLM-L6-v2 on ONNX Runtime (no PyTorch); TF-IDF fallback, announced in the UI |
| Retrieval | 0.75 x best-passage cosine + 0.25 x BM25 |
| Signals | Small hand-written checks: exclusions, open items, new channel/method/format/role, changed values, removal, wider access, vagueness, defects |
| Classifier | Multinomial logistic regression on 10 features, so every weight can be read |
| Optional LLM | Anthropic or OpenAI-compatible; versioned prompt; schema and grounding checks; falls back to local |
| Escalation | Low score, weak evidence, open items, conflicts, negation, injection wording |

One exception to the classifier: a request that plainly asks for an explicitly excluded item is decided by the document.

## Dataset

All synthetic: one fictional project (31 approved requirements, 5 exclusions, 2 open items), 62 development cases, 40 held-out cases and 5 demo scenarios. Labels were written by AI and **not reviewed by a human**. See [data/README.md](data/README.md).

## Evaluation

```bash
python evaluation/evaluate.py          # writes evaluation/results/
python evaluation/evaluate.py --llm    # also scores a configured model (writes llm_* files)
```

### Last recorded evaluation

The 40-case held-out set was scored once after the classifier was frozen. That reference run was recorded at commit `776be2d` with MiniLM embeddings. The later parser hardening changed only blueprint section/status semantics; it did not change classifier features, weights or thresholds. Targeted parser probes pass, but the full dependency-backed evaluation must be rerun after any code change before these numbers are described as a fresh measurement of the current checkout.

The recorded reference run found the correct requirement in the top three for 97% of applicable cases (38 of 39), while the classifier reached 50% accuracy and 0.50 macro F1. That gap is useful: retrieval is strong, but the decision layer is not yet reliable enough for autonomous scope decisions.

| Method | Accuracy | Macro F1 | 95% CI | Unsafe accepts | False rejects |
|---|---|---|---|---|---|
| Majority class | 40.0% | 0.190 | 0.13-0.24 | 0 | 15 |
| Keyword overlap | 42.5% | 0.291 | 0.17-0.41 | 0 | 13 |
| Embedding similarity | 42.5% | 0.364 | 0.22-0.49 | 14 | 1 |
| Hybrid, no guardrails | 47.5% | 0.450 | 0.27-0.61 | 11 | 6 |
| **ScopeGuard** | **50.0%** | **0.500** | 0.32-0.64 | **8** | **6** |

An *unsafe accept* is new or unclear work called IN_SCOPE. A *false reject* is committed work called OUT_OF_SCOPE.

| Retrieval (held-out, 39 cases) | Hit@1 | Hit@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Hybrid | 82.1% | 97.4% | 91.0% | 0.885 |

What this says:

* The development set (leave-one-out) showed 87.1% and F1 0.863. That was optimistic: the signal word lists were written alongside those cases. Trust the held-out figure.
* ScopeGuard ranks above the baselines, but the intervals overlap. n=40 cannot establish that it is better.
* All 19 errors that had a relevant requirement still showed one. The evidence is useful even when the label is wrong.
* False rejects mostly came from word lists firing on ordinary words. Unsafe accepts were mostly new behaviour described in the scope's own words, where no check fired.
* Adding BM25 slightly hurt retrieval on the development set and helped a little on held-out.

Full reference report, errors and per-case CSVs: [evaluation/results/report.md](evaluation/results/report.md). Evaluation protocol and limitations: [docs/evaluation.md](docs/evaluation.md).

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

The first run downloads the embedding model (about 90 MB) from Hugging Face. To run offline, put `onnx/model.onnx` and `tokenizer.json` in a folder and set `SCOPEGUARD_MODEL_DIR`.

## Running locally

Run from the project folder:

```bash
streamlit run app/streamlit_app.py
python -m pytest
```

## Demo

**Quick demo (no key).** Try ScopeGuard:
https://scopeguard-ai-live.streamlit.app/

> The live demo runs the local decision pipeline and keeps the final decision with a human reviewer. No autonomous contractual decision is made.

What to try
1. Open Analyze.
2. Enter a client change request.
3. Review the matched requirements and evidence.
4. Inspect the signals and recommendation.
5. Confirm the result through the human-review workflow.

> The repository contains the complete implementation, tests, evaluation protocol, and technical documentation.

**Full AI mode.** `cp .env.example .env`, then set `LLM_PROVIDER`, `LLM_MODEL` and `LLM_API_KEY` (plus `LLM_BASE_URL` for `openai_compatible`). One model call per request. The request and retrieved requirements are sent to that provider.

## Limitations

* The offline classifier is unreliable on unseen wording (above). Its score is not calibrated.
* It does not reason about who may do what, how many, or when. The access, negation and removal checks are keyword lists.
* The LLM mode is unmeasured.
* Section and sentence status is recognised by English word patterns. An exclusion worded another way is read as included, so check the **Blueprint** tab after uploading.
* One domain, one blueprint. The classifier is fitted on it, so accuracy on your blueprint is unknown.
* Hinglish is a small word list. Mostly non-Latin scripts are escalated; other Latin-script languages are not detected.
* Contradictions between two approved requirements are not detected.
* No authentication, persistence or multi-user support.
* The Hugging Face download path could not be exercised in the build environment; a local model copy was used.

## Production roadmap

1. PoC (this).
2. Internal pilot on real, permissioned blueprints, with human labels.
3. Integrations with project management, CRM and document tools.
4. Monitoring of overrides, drift and cost.
5. Wider rollout.

No integrations exist today. See [docs/roadmap.md](docs/roadmap.md).

## Responsible AI

* AI assists. It makes no commercial or contractual decision.
* Every result needs human approval; uncertain ones are flagged.
* Evidence is shown so a reviewer can disagree.
* Client text is treated as untrusted data and is not logged. See [docs/security.md](docs/security.md).

## Project structure

```
app/            Streamlit UI
src/scopeguard/ ingestion, retrieval, classification, llm, changes, evaluation, models, utils
data/           sample blueprint and labelled cases
tests/          pytest suite
evaluation/     evaluate.py and results
docs/           architecture, evaluation, security, roadmap, demo
```

Built with help from an AI coding assistant (see the commit history). Before submission, run `python scripts/submission_preflight.py` and then the full test/evaluation commands in a provisioned environment. GitHub Actions also runs the pytest suite on every push and pull request.

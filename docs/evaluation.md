# Evaluation

The numbers in [the generated report](../evaluation/results/report.md) are the last recorded reference run. They should not be presented as a fresh measurement after later code changes unless `python evaluation/evaluate.py` has been rerun successfully.

## Protocol

* **Development (62):** leave-one-out; no case is predicted by a model fitted on it. The signal lists were still written with these cases in view, so results are optimistic.
* **Held-out (40):** written by a separate AI agent given only the blueprint and labelling guide, after the classifier was frozen. Scored once. The set is now frozen and must not be edited or used for tuning. Later hardening changed blueprint section/status parsing and approval UX, so rerun the evaluation before treating the reference numbers as current-code measurements.
* Retrieval metrics do not depend on any classifier. No language-model metrics exist.

## Held-out errors (20 of 40)

| Pattern | Cases | Example |
|---|---|---|
| New behaviour in the scope's own words, no check fired | HOLD-007, 009, 016, 018, 020, 027 | "Narrow search results by price range" read as existing filters |
| Committed work called new | HOLD-001, 005, 014, 015, 034, 039 | A word list or value check fired on ordinary wording |
| Truly ambiguous given a firm label | HOLD-022, 032, 033, 035, 040 | Depends on reading the requirement's wording closely |
| Escalated when a firm label was right | HOLD-010, 011, 036 | Safe, but costs review time |

The labels have not been human-reviewed, and some are arguable.

## Review threshold

The sweep in the report is on development data only. 0.55 was not re-tuned on held-out.

## Submission validation

Run these from the repository root in a fully provisioned Python 3.11 environment:

```bash
python scripts/submission_preflight.py
python -m pytest
python evaluation/evaluate.py
```

The preflight intentionally refuses a changed held-out file. Do not tune thresholds, weights, prompts or signal lists against the frozen 40-case set.

## What to do next

1. Human-review all labels, ideally with two annotators, and report agreement.
2. Run `--llm` only on a fresh held-out set and compare; do not invent LLM metrics.
3. Collect real reviewer overrides in a pilot and refit.
4. Replace brittle word lists with a measured entailment/NLI component and evaluate it on new data.

The current held-out set has been inspected, so it is no longer blind for future changes.
